"""Light exposure history of an experiment: when and where the retina was exposed to the laser and the stimulator.

Built from the experiment history (`ExpHistory`, `ExpHistoryField`, `ExpHistoryStimLog`) to study adaptation effects
(e.g. field 2 saw the stimuli of fields 0 and 1). Everything here works on plain DataFrames, the DataJoint fetching is
in `djimaging.utils.exposure_history_dj`.

Tables
------
- **events**: one row per exposure event, in time order on the ScanM clock.
  `event='laser_scan'`: a ScanM recording (laser exposure of the scan area).
  `event='led_stimulus'`: a stimulus of the stimulator, from the QDSpy log (`time_source='qdspy+offset'`) or, for
  response recordings without a logged stimulus, from the stimulus part of the file name
  (`time_source='recording'`, assumed to run for the whole recording).
- **prior**: one row per recording, the exposure before the recording started (total, at this field, elsewhere).
- **meta**: dict with experiment-level information (setup, stimulator, calibration, clock offset) and the known gaps.
- **fields** (optional): one row per recorded field (all fields with a recording, also structure-only fields) and per
  landmark recording (optic disc, outline, other structural recordings such as blood vessel tiles), with stage
  position, scan area, retinal position (if known) and the images (`images`: {channel name: 2D array}), see
  `build_fields`. Shown as a field map in the HTML report.

Reports are written to one folder per experiment (`export_experiment`), e.g. `<experiment folder>/exposure_history/`
next to the .ini file. Existing files are never overwritten unless they are recognised as report files (`exists`).

Gaps are explicit: values that are not known are NaN/None here and written as `unknown` (and `n/a` where a value does
not apply to the event type). Each row has an `incomplete` column with `;`-separated reasons.

Position of a stimulus: the stimulator projects through the objective, so a stimulus is centered on the current scan
field. Without a simultaneous recording, the position is taken from the next recording
(`position_source='next_recording'`); this is an assumption and is tagged as such.
"""
from __future__ import annotations

import base64
import html
import io
import json
import os
import warnings
from collections.abc import Iterable, Mapping
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from djimaging.utils.exp_history_utils import name_words

UNKNOWN = 'unknown'
NOT_APPLICABLE = 'n/a'

ALWAYS_GAPS = (
    'Laser power is not recorded digitally (only on paper).',
    'Focus and live scans that were not saved are not registered.',
    'Stimulator intensity is given in input units (0-255) per LED; see the calibration of the stimulator.',
)

EVENT_COLUMNS = [
    'event', 't_start', 't_end', 't_start_rel_s', 't_end_rel_s', 'dur_s', 'time_source',
    'rec_name', 'kind', 'field', 'field_source', 'stimulus', 'stim_name', 'listed', 'aborted',
    'x_um', 'y_um', 'z_um', 'position_source',
    'scan_type', 'zoom', 'scan_width_um', 'scan_height_um', 'scan_depth_um', 'pixel_dwell_us',
    'mean_uv', 'mean_green', 'extent_x_um', 'extent_y_um', 'level_source', 'stim_md5', 'log_idx', 'stim_idx',
    'has_presentation', 'n_traces', 'motion_slow_range_px', 'motion_trust_median', 'motion_n_rois_flagged',
    'incomplete',
]

NUMERIC_EVENT_COLUMNS = [
    'dur_s', 'x_um', 'y_um', 'z_um', 'zoom', 'scan_width_um', 'scan_height_um', 'scan_depth_um', 'pixel_dwell_us',
    'mean_uv', 'mean_green', 'extent_x_um', 'extent_y_um', 'log_idx', 'stim_idx', 'n_traces',
    'motion_slow_range_px', 'motion_trust_median', 'motion_n_rois_flagged']

# Columns that do not apply to one of the event types: written as `n/a` instead of `unknown`
_LASER_ONLY = ['kind', 'scan_type', 'zoom', 'scan_width_um', 'scan_height_um', 'scan_depth_um', 'pixel_dwell_us',
               'has_presentation', 'n_traces', 'motion_slow_range_px', 'motion_trust_median',
               'motion_n_rois_flagged']
_LED_ONLY = ['mean_uv', 'mean_green', 'extent_x_um', 'extent_y_um', 'level_source', 'stim_md5', 'log_idx',
             'stim_idx']

PRIOR_COLUMNS = [
    'rec_name', 'field', 'kind', 'stimulus', 'listed', 't_start', 't_start_rel_s',
    'prior_laser_s', 'prior_laser_s_this_field', 'prior_laser_s_other_fields', 'prior_laser_s_unknown_field',
    'prior_led_s', 'prior_led_s_this_field', 'prior_led_s_this_field_inferred', 'prior_led_s_other_fields',
    'prior_led_s_unknown_field', 'prior_led_uv_dose', 'prior_led_green_dose', 'prior_led_s_levels_unknown',
    'prior_fields', 'prior_stimuli_this_field', 'incomplete',
]

# Field map: one row per field and one per landmark recording. `status` of fields: 'response' (at least one response
# recording), 'structure' (only structural recordings of the field, e.g. high resolution stacks). `status` of landmarks
# (recordings that are not fields, see `UserInfo` aliases): 'optic_disc', 'outline', 'landmark' (other structural
# recordings, e.g. blood vessel tiles); landmark rows of one series share their `field` label. Positions are stage
# positions.
FIELD_COLUMNS = [
    'field', 'status', 't_first', 'x_um', 'y_um', 'z_um', 'width_um', 'height_um', 'scan_type', 'angle_deg',
    'ventral_dorsal_pos_um', 'temporal_nasal_pos_um', 'retinal_source', 'n_response', 'n_structure', 'rec_names',
    'image_rec', 'image_source', 'image_issue',
]
FIELD_STATUSES = ('response', 'structure', 'optic_disc', 'outline', 'landmark')
FIELD_ROW_STATUSES = ('response', 'structure')  # rows that are fields
LANDMARK_KINDS = {'od': 'optic_disc', 'outline': 'outline', 'structure': 'landmark'}  # recording kind -> status
NO_STIMULUS_KINDS = ('hr', 'od', 'outline', 'structure')  # recording kinds without a stimulus
DEFAULT_IMAGE_CMAPS = {'wDataCh0': 'viridis', 'wDataCh1': 'Reds'}


def landmark_label(kind: str, name_label: str | None) -> str:
    """Label of a landmark recording that is not linked to a field: 'optic disc', else the field label of its file
    name (shared by a series, e.g. `Vessels/RR` for `M1_RR_Vessels_0`, `M1_RR_Vessels_1`, ...), else its kind."""
    if kind == 'od':
        return 'optic disc'
    return name_label if _notna(name_label) else kind


# Report files of `export_experiment`; only these are ever written to a report folder
GENERATOR = 'djimaging.utils.exposure_history'
REPORT_FILES = dict(events='exposure_events.csv', prior='prior_exposure.csv', fields='fields.csv',
                    meta='experiment_meta.json', html='exposure_history.html')
EXISTS_OPTIONS = ('error', 'skip', 'overwrite')


# ----------------------------------------------------------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------------------------------------------------------
def build_events(recordings: pd.DataFrame, stims: pd.DataFrame | None = None, clock_offset_s: float | None = None,
                 exp_date: date | None = None, light_levels: pd.DataFrame | None = None) -> pd.DataFrame:
    """All laser and stimulator exposure events of one experiment in time order.

    Parameters
    ----------
    recordings : pd.DataFrame
        One row per recording (`ExpHistory.Recording`). Required: `rec_name`, `rec_start` (datetime or None),
        `rec_dur_s`. Optional: `kind`, `field` (field label, None if not linked to a field), `stim_token`,
        `stim_name` (listed stimulus names joined by `;`, empty or None if unlisted), `listed` (bool, None: unknown),
        `stopped_early`, `absx`, `absy`, `absz`, `zoom`, `pixel_size_um`, `nxpix`, `nypix`, `nzpix`, `z_step_um`,
        `real_pix_dur_us`, `scan_type`, `header_issue`, and the processing status `has_presentation`, `n_traces`,
        `motion_slow_range_px`, `motion_trust_median`, `motion_n_rois_flagged`.
    stims : pd.DataFrame | None
        One row per logged stimulus (`ExpHistoryStimLog.Stim` joined with the QDSpy log). Required: `t_start`
        (time of day, QDSpy clock), `t_dur_s`, `rec_name` (recording it started in, None if none). Optional:
        `t_end`, `stim_file_name`, `stim_md5`, `stim_name` (Stimulus name if listed), `aborted`, `log_idx`,
        `stim_idx`, `status` (rows with 'outside', i.e. of other experiments, are ignored).
        None: no QDSpy log for this experiment.
    clock_offset_s : float | None
        Add to QDSpy times to get ScanM times (`ExpHistoryStimLog.clock_offset_s`). None: unknown, the QDSpy times
        are used unchanged and tagged.
    exp_date : date | None
        Date of the QDSpy times. Default: date of the first recording start.
    light_levels : pd.DataFrame | None
        Mean light level and extent per stimulus, see `lookup_light_levels`.

    Returns
    -------
    pd.DataFrame
        Columns `EVENT_COLUMNS`, sorted by `t_start` (events without time last).
    """
    recs = _prepare_recordings(recordings)
    if exp_date is None:
        starts = recs['rec_start'].dropna()
        exp_date = starts.min().date() if len(starts) > 0 else None

    rows = [_laser_row(r) for r in recs.to_dict('records')]

    logged_recs = set()
    if stims is not None and 'status' in stims:  # drop stimuli of other experiments sharing the QDSpy log
        stims = stims[stims['status'] != 'outside']
    if stims is not None and len(stims) > 0:
        for s in stims.to_dict('records'):
            rows.append(_logged_stim_row(s, recs, clock_offset_s, exp_date, light_levels))
            if _notna(s.get('rec_name')):
                logged_recs.add(s['rec_name'])

    # Response recordings without a logged stimulus: the stimulus of the file name was (presumably) shown
    for r in recs.to_dict('records'):
        if r.get('kind') == 'response' and _notna(r.get('stim_token')) and r['rec_name'] not in logged_recs:
            rows.append(_file_name_stim_row(r, has_log=stims is not None, light_levels=light_levels))

    events = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    events = _sort_events(events)
    t0 = events['t_start'].dropna().min() if events['t_start'].notna().any() else None
    events['t_start_rel_s'] = [_rel_s(t, t0) for t in events['t_start']]
    events['t_end_rel_s'] = [_rel_s(t, t0) for t in events['t_end']]
    return events.reset_index(drop=True)


def _prepare_recordings(recordings: pd.DataFrame) -> pd.DataFrame:
    recs = recordings.copy()
    for col in ['kind', 'field', 'stim_token', 'stim_name', 'listed', 'stopped_early', 'absx', 'absy', 'absz', 'zoom',
                'pixel_size_um', 'nxpix', 'nypix', 'nzpix', 'z_step_um', 'real_pix_dur_us', 'scan_type',
                'header_issue', 'has_presentation', 'n_traces', 'motion_slow_range_px', 'motion_trust_median',
                'motion_n_rois_flagged']:
        if col not in recs:
            recs[col] = None
    recs['rec_start'] = pd.to_datetime(recs['rec_start'])
    recs = recs.astype(object).where(recs.notna(), None)
    recs['rec_start'] = pd.Series([None if v is None else pd.Timestamp(v).to_pydatetime() for v in recs['rec_start']],
                                  index=recs.index, dtype=object)
    starts = [v if v is not None else datetime.max for v in recs['rec_start']]
    return recs.iloc[np.argsort(starts, kind='stable')].reset_index(drop=True)


def _laser_row(r: dict) -> dict:
    incomplete = []
    t_start = r.get('rec_start')
    dur = _float(r.get('rec_dur_s'))
    if t_start is None:
        incomplete.append('start_time')
    if dur is None:
        incomplete.append('duration')
    t_end = t_start + timedelta(seconds=dur) if (t_start is not None and dur is not None) else None
    if r.get('field') is None:
        incomplete.append('field')
    pos = [_float(r.get(k)) for k in ('absx', 'absy', 'absz')]
    if any(p is None for p in pos):
        incomplete.append('position')
    pixel_size = _float(r.get('pixel_size_um'))
    width = _mul(pixel_size, r.get('nxpix'))
    height = _mul(pixel_size, r.get('nypix')) if r.get('scan_type') in ('xy', 'xyz') else None
    depth = _mul(_float(r.get('z_step_um')), r.get('nzpix')) if r.get('scan_type') in ('xz', 'xyz') else None
    if r.get('scan_type') == 'xz':
        height = None
    if width is None:
        incomplete.append('scan_area')
    if r.get('stopped_early'):
        incomplete.append('stopped_early')
    if r.get('header_issue'):
        incomplete.append('header_issue')
    listed = _listed_label(r.get('listed'), r.get('kind'))

    has_pres = r.get('has_presentation')
    if listed == 'listed' and not has_pres:
        incomplete.append('no_presentation' if has_pres is False else 'processing_unknown')

    return dict(
        event='laser_scan', t_start=t_start, t_end=t_end, dur_s=dur, time_source='scanm' if t_start else UNKNOWN,
        rec_name=r['rec_name'], kind=r.get('kind'), field=r.get('field'),
        field_source='recording' if r.get('field') is not None else UNKNOWN,
        # The stimulus part of the name of a recording without stimulus is not a stimulus (e.g. the tile number of
        # `M1_RR_Vessels_3`), see `NO_STIMULUS_KINDS`
        stimulus=r.get('stim_token') if r.get('kind') not in NO_STIMULUS_KINDS else None,
        stim_name=r.get('stim_name') if _notna(r.get('stim_name')) else None,
        listed=listed,
        aborted=r.get('stopped_early'),
        x_um=pos[0], y_um=pos[1], z_um=pos[2], position_source='recording' if None not in pos else UNKNOWN,
        scan_type=r.get('scan_type'), zoom=_float(r.get('zoom')), scan_width_um=width, scan_height_um=height,
        scan_depth_um=depth, pixel_dwell_us=_float(r.get('real_pix_dur_us')),
        has_presentation=has_pres if listed == 'listed' else None,
        n_traces=r.get('n_traces'), motion_slow_range_px=_float(r.get('motion_slow_range_px')),
        motion_trust_median=_float(r.get('motion_trust_median')),
        motion_n_rois_flagged=r.get('motion_n_rois_flagged'),
        incomplete=';'.join(incomplete))


def _logged_stim_row(s: dict, recs: pd.DataFrame, clock_offset_s: float | None, exp_date: date | None,
                     light_levels: pd.DataFrame | None) -> dict:
    incomplete = []
    sod = _seconds_of_day(s.get('t_start'))
    dur = _float(s.get('t_dur_s'))
    if dur is not None and dur < 0:
        dur = None
    if dur is None:
        sod_end = _seconds_of_day(s.get('t_end'))
        dur = sod_end - sod if (sod is not None and sod_end is not None and sod_end >= sod) else None
    if dur is None:
        incomplete.append('duration')

    if sod is None or exp_date is None:
        t_start, time_source = None, UNKNOWN
        incomplete.append('start_time')
    else:
        t_start = datetime.combine(exp_date, time()) + timedelta(seconds=sod + (clock_offset_s or 0.))
        time_source = 'qdspy+offset' if clock_offset_s is not None else 'qdspy_unaligned'
        if clock_offset_s is None:
            incomplete.append('clock_offset')
    t_end = t_start + timedelta(seconds=dur) if (t_start is not None and dur is not None) else None

    rec = _recording_for_stim(s.get('rec_name'), t_start, recs)
    if rec is None:
        position_source = UNKNOWN
        incomplete.append('position')
    else:
        position_source = 'simultaneous_recording' if rec['rec_name'] == s.get('rec_name') else 'next_recording'
    if rec is not None and position_source == 'next_recording':
        incomplete.append('position_from_next_recording')
    field = rec.get('field') if rec is not None else None
    if field is None:
        incomplete.append('field')

    levels = lookup_light_levels(light_levels, md5=s.get('stim_md5'), file_name=s.get('stim_file_name'),
                                 stim_name=s.get('stim_name'))
    if levels is None or levels.get('mean_uv') is None or levels.get('mean_green') is None:
        incomplete.append('light_levels')
    levels = levels or {}

    return dict(
        event='led_stimulus', t_start=t_start, t_end=t_end, dur_s=dur, time_source=time_source,
        rec_name=s.get('rec_name') if _notna(s.get('rec_name')) else None,
        field=field, field_source=position_source if field is not None else UNKNOWN,
        stimulus=s.get('stim_file_name'), stim_name=s.get('stim_name') if _notna(s.get('stim_name')) else None,
        listed='listed' if _notna(s.get('stim_name')) else 'unlisted', aborted=_bool(s.get('aborted')),
        x_um=_float(rec.get('absx')) if rec is not None else None,
        y_um=_float(rec.get('absy')) if rec is not None else None,
        z_um=_float(rec.get('absz')) if rec is not None else None,
        position_source=position_source,
        mean_uv=levels.get('mean_uv'), mean_green=levels.get('mean_green'),
        extent_x_um=levels.get('extent_x_um'), extent_y_um=levels.get('extent_y_um'),
        stim_md5=s.get('stim_md5'), log_idx=s.get('log_idx'), stim_idx=s.get('stim_idx'),
        incomplete=';'.join(incomplete))


def _file_name_stim_row(r: dict, has_log: bool, light_levels: pd.DataFrame | None) -> dict:
    incomplete = ['stimulus_from_file_name']
    if has_log:
        incomplete.append('not_in_log')
    t_start = r.get('rec_start')
    dur = _float(r.get('rec_dur_s'))
    if t_start is None:
        incomplete.append('start_time')
    if dur is None:
        incomplete.append('duration')
    stim_names = [n for n in str(r.get('stim_name') or '').split(';') if n]
    levels = lookup_light_levels(light_levels, stim_name=stim_names[0] if len(stim_names) == 1 else None,
                                 file_name=r.get('stim_token'))
    if levels is None or levels.get('mean_uv') is None or levels.get('mean_green') is None:
        incomplete.append('light_levels')
    levels = levels or {}
    pos = [_float(r.get(k)) for k in ('absx', 'absy', 'absz')]
    if any(p is None for p in pos):
        incomplete.append('position')
    if r.get('field') is None:
        incomplete.append('field')
    return dict(
        event='led_stimulus', t_start=t_start,
        t_end=t_start + timedelta(seconds=dur) if (t_start is not None and dur is not None) else None,
        dur_s=dur, time_source='recording' if t_start is not None else UNKNOWN,
        rec_name=r['rec_name'], field=r.get('field'),
        field_source='simultaneous_recording' if r.get('field') is not None else UNKNOWN,
        stimulus=r.get('stim_token'), stim_name=r.get('stim_name') if _notna(r.get('stim_name')) else None,
        listed=_listed_label(r.get('listed'), r.get('kind')), aborted=r.get('stopped_early'),
        x_um=pos[0], y_um=pos[1], z_um=pos[2],
        position_source='simultaneous_recording' if None not in pos else UNKNOWN,
        mean_uv=levels.get('mean_uv'), mean_green=levels.get('mean_green'),
        extent_x_um=levels.get('extent_x_um'), extent_y_um=levels.get('extent_y_um'),
        incomplete=';'.join(incomplete))


def _recording_for_stim(rec_name, t_start: datetime | None, recs: pd.DataFrame) -> dict | None:
    """The simultaneous recording, else the next recording (by start time) with a known position."""
    if _notna(rec_name):
        match = recs[recs['rec_name'] == rec_name]
        if len(match) > 0:
            return match.iloc[0].to_dict()
    if t_start is None:
        return None
    for r in recs.to_dict('records'):
        if r['rec_start'] is not None and r['rec_start'] >= t_start and r.get('absx') is not None:
            return r
    return None


def lookup_light_levels(light_levels: pd.DataFrame | None, md5: str | None = None, file_name: str | None = None,
                        stim_name: str | None = None) -> dict | None:
    """Mean light level and extent of a stimulus.

    Parameters
    ----------
    light_levels : pd.DataFrame | None
        One row per stimulus with `match_md5`, `match_file_name`, `match_stim_name` (each may be None) and
        `mean_uv`, `mean_green` (time-averaged mean of the LED input in 0..255), `extent_x_um`, `extent_y_um`
        (size of the stimulated area on the retina; None: unknown).
    md5, file_name, stim_name : str | None
        QDSpy md5, QDSpy file name (or stimulus part of the file name), Stimulus name. Matched in this order;
        names are compared case-insensitively.

    Returns
    -------
    dict | None
        The values of the first matching row (NaN as None), None if no row matches.
    """
    if light_levels is None or len(light_levels) == 0:
        return None
    for col, value in (('match_md5', md5), ('match_file_name', file_name), ('match_stim_name', stim_name)):
        if col not in light_levels or not _notna(value):
            continue
        values = light_levels[col].astype(object).where(light_levels[col].notna(), None)
        hits = [i for i, v in enumerate(values) if v is not None and str(v).lower() == str(value).lower()]
        if hits:
            row = light_levels.iloc[hits[0]]
            return {k: (None if not _notna(row.get(k)) else float(row.get(k)))
                    for k in ('mean_uv', 'mean_green', 'extent_x_um', 'extent_y_um')}
    return None


def summarize_prior_exposure(events: pd.DataFrame) -> pd.DataFrame:
    """Exposure before each recording started: laser and stimulator time in s (total, this field, other fields,
    unknown field), the light dose of the stimulator (mean LED input x time, in input units x s), the fields
    scanned before and the stimuli shown at this field before.

    Events that overlap the recording start are counted up to the start. Events without start time are not counted
    (tag `events_without_time`), stimulator events with unknown light level are not part of the dose
    (`prior_led_s_levels_unknown`), and stimulator events with a position from the next recording are counted
    separately for this field (`prior_led_s_this_field_inferred`, also part of `prior_led_s_this_field`).
    """
    rows = []
    timed = events[events['t_start'].notna()]
    n_untimed = int(events['t_start'].isna().sum())
    for rec in events[events['event'] == 'laser_scan'].to_dict('records'):
        row = {k: rec.get(k) for k in ('rec_name', 'field', 'kind', 'stimulus', 'listed', 't_start',
                                       't_start_rel_s')}
        incomplete = []
        if rec['t_start'] is None or pd.isna(rec['t_start']):
            rows.append({**row, 'incomplete': 'start_time'})
            continue
        t_rec = rec['t_start']
        before = timed[timed['t_start'] < t_rec]
        durs = np.array([_clipped_dur(e, t_rec) for e in before.to_dict('records')], dtype=float)
        if np.any(np.isnan(durs)):
            incomplete.append('duration')
        durs = np.nan_to_num(durs)
        is_laser = (before['event'] == 'laser_scan').to_numpy()
        is_led = ~is_laser
        field = rec.get('field')
        fields = before['field'].to_numpy(dtype=object)
        unknown_field = np.array([not _notna(f) for f in fields], dtype=bool)
        if field is None or not _notna(field):
            incomplete.append('field')
            this_field = np.zeros(len(before), dtype=bool)
            other_field = np.zeros(len(before), dtype=bool)
            unknown_field = np.ones(len(before), dtype=bool)
        else:
            this_field = np.array([_notna(f) and f == field for f in fields], dtype=bool)
            other_field = ~this_field & ~unknown_field
        inferred = (before['position_source'] == 'next_recording').to_numpy()

        uv = pd.to_numeric(before['mean_uv'], errors='coerce').to_numpy(dtype=float)
        green = pd.to_numeric(before['mean_green'], errors='coerce').to_numpy(dtype=float)
        levels_unknown = is_led & (np.isnan(uv) | np.isnan(green))

        row.update(
            prior_laser_s=durs[is_laser].sum(),
            prior_laser_s_this_field=durs[is_laser & this_field].sum(),
            prior_laser_s_other_fields=durs[is_laser & other_field].sum(),
            prior_laser_s_unknown_field=durs[is_laser & unknown_field].sum(),
            prior_led_s=durs[is_led].sum(),
            prior_led_s_this_field=durs[is_led & this_field].sum(),
            prior_led_s_this_field_inferred=durs[is_led & this_field & inferred].sum(),
            prior_led_s_other_fields=durs[is_led & other_field].sum(),
            prior_led_s_unknown_field=durs[is_led & unknown_field].sum(),
            prior_led_uv_dose=float(np.nansum(uv[is_led] * durs[is_led])),
            prior_led_green_dose=float(np.nansum(green[is_led] * durs[is_led])),
            prior_led_s_levels_unknown=durs[levels_unknown].sum(),
            prior_fields=';'.join(_unique([f for f, la in zip(fields, is_laser) if la and _notna(f)])),
            prior_stimuli_this_field=';'.join(
                f"{e['stimulus']}{'*' if e['position_source'] == 'next_recording' else ''}"
                for e, m in zip(before.to_dict('records'), is_led & this_field) if m),
        )
        if row['prior_led_s_levels_unknown'] > 0:
            incomplete.append('light_levels')
        if row['prior_led_s_this_field_inferred'] > 0:
            incomplete.append('position_from_next_recording')
        if row['prior_led_s_unknown_field'] > 0 or row['prior_laser_s_unknown_field'] > 0:
            incomplete.append('events_without_field')
        if n_untimed > 0:
            incomplete.append('events_without_time')
        if (before['time_source'] == 'qdspy_unaligned').any():
            incomplete.append('clock_offset')
        row['incomplete'] = ';'.join(incomplete)
        rows.append(row)
    return pd.DataFrame(rows, columns=PRIOR_COLUMNS)


def experiment_gaps(events: pd.DataFrame, meta: Mapping) -> list[str]:
    """Experiment-level gaps: always-known limits and the gaps found in this experiment."""
    gaps = list(ALWAYS_GAPS)
    if not meta.get('has_stim_log'):
        gaps.append('No QDSpy log: stimuli are taken from the file names of the recordings only.')
    elif meta.get('clock_offset_s') is None:
        gaps.append('Clock offset between QDSpy and ScanM unknown: stimulus times are not aligned.')
    else:
        gaps.append(f"Stimulus times are shifted by an estimated {_fmt_shift(float(meta['clock_offset_s']))} "
                    f"(QDSpy to ScanM clock), see Clock alignment.")
    if meta.get('stimulator_id') is None:
        gaps.append('No stimulator assigned: geometry, color map and calibration unknown.')
    elif meta.get('stimulator_confidence') not in (None, 'high'):
        gaps.append(f"Stimulator confidence {meta['stimulator_confidence']}: {meta.get('stimulator_reason')}")
    if meta.get('unscanned_files'):
        gaps.append(f"{len(meta['unscanned_files'])} ScanM file(s) in other folders are not registered.")
    led = events[events['event'] == 'led_stimulus']
    laser = events[events['event'] == 'laser_scan']
    counts = [
        (int(events['t_start'].isna().sum()), 'event(s) without start time'),
        (int((laser['field'].isna()).sum()), 'recording(s) not linked to a field'),
        (int((led['position_source'] == 'next_recording').sum()),
         'stimulus/stimuli without simultaneous recording (position from the next recording)'),
        (int((led['position_source'] == UNKNOWN).sum()), 'stimulus/stimuli with unknown position'),
        (int(led['incomplete'].str.contains('light_levels').sum()), 'stimulus/stimuli with unknown light level'),
        (int((led['time_source'] == 'recording').sum()),
         'stimulus/stimuli only known from the file name (timing = recording)'),
    ]
    gaps += [f"{n} {text}." for n, text in counts if n > 0]
    return gaps


OVERRUN_TOLERANCE_S = 2.  # A stimulus that ends this much later than its recording counts as overrunning it


def clock_alignment(events: pd.DataFrame, meta: Mapping) -> dict:
    """How the stimulus times (QDSpy clock) were shifted to the recording clock (ScanM) and how well they fit.

    Returns a dict with `status` ('aligned', 'not_aligned', 'no_log'), `clock_offset_s` and, for logged stimuli
    placed with the offset: `n_logged`, `n_in_recording` (start during a recording), `n_fully_in_recording`,
    `lag_s_min/median/max` (stimulus start - recording start) and `overrunning` (list of
    `(rec_name, stimulus, overrun_s)`, stimuli that end more than `OVERRUN_TOLERANCE_S` after their recording).
    Uses `t_start_rel_s`/`t_end_rel_s`, so it works with the output of `build_events`, `read_csv` and `read_nwb`.
    """
    offset = _float(meta.get('clock_offset_s'))
    if not meta.get('has_stim_log'):
        return dict(status='no_log', clock_offset_s=None)
    led = events[events['event'] == 'led_stimulus']
    logged = led[led['time_source'].isin(['qdspy+offset', 'qdspy_unaligned'])]
    out = dict(status='aligned' if offset is not None else 'not_aligned', clock_offset_s=offset,
               n_logged=len(logged))
    if offset is None:
        return out
    laser = events[(events['event'] == 'laser_scan') & events['rec_name'].notna()]
    rec_t = {r['rec_name']: (_float(r['t_start_rel_s']), _float(r['t_end_rel_s'])) for r in laser.to_dict('records')}
    lags, overrunning, n_in, n_full = [], [], 0, 0
    for e in logged.to_dict('records'):
        if e.get('position_source') != 'simultaneous_recording' or e.get('rec_name') not in rec_t:
            continue
        r0, r1 = rec_t[e['rec_name']]
        s0, s1 = _float(e.get('t_start_rel_s')), _float(e.get('t_end_rel_s'))
        if r0 is None or s0 is None:
            continue
        n_in += 1
        lags.append(s0 - r0)
        if s1 is not None and r1 is not None and s1 - r1 > OVERRUN_TOLERANCE_S:
            overrunning.append((e['rec_name'], e.get('stimulus'), s1 - r1))
        else:
            n_full += 1
    out.update(n_in_recording=n_in, n_fully_in_recording=n_full, overrunning=overrunning,
               lag_s_min=float(np.min(lags)) if lags else None,
               lag_s_median=float(np.median(lags)) if lags else None,
               lag_s_max=float(np.max(lags)) if lags else None)
    return out


def _fmt_shift(offset_s: float, signed: bool = True) -> str:
    """Shift in s, with minutes if at least one minute, e.g. '-303.0 s (-5 min 3 s)' or '303.0 s (5 min 3 s)'."""
    sign = ('+' if offset_s >= 0 else '-') if signed else ''
    m, s = divmod(abs(offset_s), 60)
    return f"{sign}{abs(offset_s):.1f} s" + (f" ({sign}{int(m)} min {s:.0f} s)" if m >= 1 else '')


def _clock_section(events: pd.DataFrame, meta: Mapping) -> str:
    c = clock_alignment(events, meta)
    head = "<section class='clock'><h2>Clock alignment (assumed time shift)</h2>"
    if c['status'] == 'no_log':
        return (head + "<p>No QDSpy log: stimuli are only known from the recording file names and are drawn at the "
                       "time of their recording. No time shift is applied.</p></section>")
    if c['status'] == 'not_aligned':
        return (head + "<p class='warn'><b>Stimulus times are NOT aligned to the recordings.</b> The clock offset "
                       "between the stimulus PC (QDSpy) and the recording PC (ScanM) could not be estimated (no "
                       "logged stimulus fits a recording within the allowed offset). Stimuli are drawn at their QDSpy "
                       "time; their position relative to the laser scans is meaningless "
                       f"({c['n_logged']} logged stimuli).</p></section>")
    offset = c['clock_offset_s']
    ahead = 'behind' if offset >= 0 else 'ahead of'
    parts = [head,
             f"<p class='shift'>All {c['n_logged']} logged stimulus times are shifted by <b>{_e(_fmt_shift(offset))}"
             f"</b> (QDSpy time + shift = ScanM time): the stimulus PC clock is assumed to be "
             f"{_e(_fmt_shift(offset, signed=False))} {ahead} the recording PC clock.</p>",
             "<p>The two PCs have independent clocks. The shift is <b>estimated, not measured</b>: one constant for "
             "the whole experiment (drift is neglected), fitted to all recordings at once. It is the shift that puts "
             "a stimulus of the name in the file name into most recordings (aborted test runs do not count), then "
             "fits most logged stimuli completely into a recording, then has the shortest delays from recording "
             "start to stimulus start. If that delay was never zero, the true shift is somewhat larger (by at most "
             "the smallest delay).</p>",
             "<table class='kv'>",
             f"<tr><th>stimuli starting during a recording</th><td>{c['n_in_recording']} of {c['n_logged']}</td></tr>",
             f"<tr><th>of these fully inside their recording</th><td>{c['n_fully_in_recording']}</td></tr>"]
    if c['lag_s_median'] is not None:
        parts.append(f"<tr><th>delay recording start &rarr; stimulus start</th><td>min {c['lag_s_min']:.1f} s, "
                     f"median {c['lag_s_median']:.1f} s, max {c['lag_s_max']:.1f} s</td></tr>")
    parts.append("</table>")
    if c['overrunning']:
        items = ''.join(f"<li>{_e(s)} in {_e(r)}: ends {o:.0f} s after the recording</li>"
                        for r, s, o in c['overrunning'])
        parts.append(f"<p class='warn'>{len(c['overrunning'])} stimulus/stimuli end more than "
                     f"{OVERRUN_TOLERANCE_S:.0f} s after their recording. A few: recording stopped early. Many, with "
                     f"stimuli consistently in the recording after the one their name suggests: the shift is "
                     f"probably wrong.</p><ul>{items}</ul>")
    parts.append("</section>")
    return ''.join(parts)


_FIELD_KINDS = ('response', 'hr', 'unknown')  # recordings of a field; 'unknown': no stimulus part in the name
_SCAN_TYPE_PREFERENCE = {'xy': 0, 'xyz': 1, 'xz': 2}


def build_fields(recordings: pd.DataFrame, field_info: Mapping[str, Mapping] | None = None,
                 retinal: Mapping[str, tuple] | None = None) -> pd.DataFrame:
    """One row per recorded field and per landmark recording (optic disc, outline and other structural recordings, see
    `LANDMARK_KINDS`) of one experiment.

    Parameters
    ----------
    recordings : pd.DataFrame
        One row per recording. Required: `rec_name`, `kind`, `field` (field label, None if the recording has no field
        part in its name). Optional: `rec_start`, `absx`, `absy`, `absz`, `pixel_size_um`, `nxpix`, `nypix`,
        `scan_type`, `angle_deg`.
    field_info : Mapping | None
        Per field label, values that replace the ones taken from the recordings, e.g. from the Field table:
        `x_um`, `y_um`, `z_um`, `width_um`, `height_um`, `scan_type`, `image_rec`, `image_source`, `images`.
    retinal : Mapping | None
        Per field label (or rec_name for landmarks): (ventral_dorsal_pos_um, temporal_nasal_pos_um, source).

    Returns
    -------
    pd.DataFrame
        Columns `FIELD_COLUMNS` and `images` (None; filled from `field_info` or later). Fields in order of their first
        recording, then the landmarks. `status` is 'response' if the field has at least one response recording, else
        'structure'. The geometry is that of `image_rec`: the first xy recording (response recordings first), else
        xyz, else xz recording. Landmarks: one row per recording with its own geometry; `field` is the field label of
        the recording (shared by a series, e.g. all tiles of `Vessels`), else 'outline' / 'structure'; optic discs
        are named 'optic disc' (numbered if several). `image_rec` of a landmark is the recording itself (images are
        loaded later, e.g. by `exposure_history_dj.fetch_field_map`).
    """
    field_info = field_info or {}
    retinal = retinal or {}
    recs = recordings.copy()
    for col in ('rec_start', 'absx', 'absy', 'absz', 'pixel_size_um', 'nxpix', 'nypix', 'scan_type', 'angle_deg'):
        if col not in recs:
            recs[col] = None
    recs = recs.astype(object).where(recs.notna(), None)
    starts = [pd.Timestamp(v) if v is not None else pd.Timestamp.max for v in recs['rec_start']]
    recs = recs.iloc[np.argsort(np.array(starts, dtype='datetime64[ns]'), kind='stable')]

    rows = []
    is_field = recs['kind'].isin(_FIELD_KINDS) & recs['field'].notna()
    for label in _unique(recs.loc[is_field, 'field']):
        group = recs[is_field & (recs['field'] == label)]
        n_response = int((group['kind'] == 'response').sum())
        best = min(group.to_dict('records'), key=lambda r: (
            _SCAN_TYPE_PREFERENCE.get(r['scan_type'], 3), r['kind'] != 'response'))
        row = _geometry_row(best)
        row.update(field=label, status='response' if n_response > 0 else 'structure',
                   t_first=group['rec_start'].iloc[0], n_response=n_response, n_structure=len(group) - n_response,
                   rec_names=';'.join(group['rec_name']), image_rec=best['rec_name'], image_source=None,
                   image_issue=None, images=None)
        row.update({k: v for k, v in dict(field_info.get(label, {})).items() if v is not None})
        rows.append(row)

    for kind, status in LANDMARK_KINDS.items():
        group = recs[recs['kind'] == kind]
        for i, r in enumerate(group.to_dict('records')):
            row = _geometry_row(r)
            name = landmark_label(kind, r['field'])
            if kind == 'od' and len(group) > 1:
                name = f"{name} {i + 1}"
            row.update(field=name, status=status, t_first=r['rec_start'], n_response=0, n_structure=1,
                       rec_names=r['rec_name'], image_rec=r['rec_name'], image_source=None, image_issue=None,
                       images=None)
            rows.append(row)

    for row in rows:
        key = row['field'] if row['status'] in FIELD_ROW_STATUSES else row['rec_names']
        vd, tn, source = retinal.get(key, (None, None, None))
        row.update(ventral_dorsal_pos_um=_float(vd), temporal_nasal_pos_um=_float(tn),
                   retinal_source=source if _notna(vd) else None)
    return pd.DataFrame(rows, columns=FIELD_COLUMNS + ['images'])


def _geometry_row(r: Mapping) -> dict:
    pixel_size = _float(r.get('pixel_size_um'))
    pixel_size = pixel_size if pixel_size is not None and pixel_size > 0 else None
    scan_type = r.get('scan_type')
    return dict(x_um=_float(r.get('absx')), y_um=_float(r.get('absy')), z_um=_float(r.get('absz')),
                width_um=_mul(pixel_size, r.get('nxpix')),
                height_um=_mul(pixel_size, r.get('nypix')) if scan_type in ('xy', 'xyz') else None,
                scan_type=scan_type, angle_deg=_float(r.get('angle_deg')))


def field_image(stack: np.ndarray, scan_type: str | None = None) -> np.ndarray:
    """2D image of a channel stack (x, y, frames): median over time, max projection for xyz stacks."""
    stack = np.asarray(stack, dtype=np.float32)
    if stack.ndim == 2:
        return stack
    if scan_type == 'xyz':
        return np.nanmax(stack, axis=2)
    return np.nanmedian(stack, axis=2)


# ----------------------------------------------------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------------------------------------------------
def to_display(df: pd.DataFrame) -> pd.DataFrame:
    """Copy with `unknown` for missing values and `n/a` for values that do not apply to the event type."""
    out = df.astype(object).where(df.notna(), None)
    if 'event' in out:
        for cols, event in ((_LASER_ONLY, 'led_stimulus'), (_LED_ONLY, 'laser_scan')):
            mask = out['event'] == event
            for col in cols:
                if col in out:
                    out.loc[mask, col] = NOT_APPLICABLE
    if 'kind' in out:  # recordings without a stimulus
        no_stim = out['kind'].isin(NO_STIMULUS_KINDS)
        for col in ('listed', 'stimulus', 'stim_name'):
            if col in out:
                out.loc[no_stim & out[col].isna(), col] = NOT_APPLICABLE
    for col in out.columns:
        if col == 'incomplete':
            out[col] = out[col].fillna('')
        else:
            out[col] = out[col].apply(lambda v: UNKNOWN if v is None else v)
    return out


def write_csv(out_dir: str, events: pd.DataFrame, prior: pd.DataFrame, meta: Mapping,
              fields: pd.DataFrame | None = None) -> dict:
    """Write `exposure_events.csv`, `prior_exposure.csv`, `fields.csv` (without images; only the header if `fields`
    is None) and `experiment_meta.json` to `out_dir` (created). Overwrites without checks, see `export_experiment`.
    Returns the file paths."""
    os.makedirs(out_dir, exist_ok=True)
    files = {k: os.path.join(out_dir, REPORT_FILES[k]) for k in ('events', 'prior', 'fields', 'meta')}
    to_display(events).to_csv(files['events'], index=False)
    to_display(prior).to_csv(files['prior'], index=False)
    fields = pd.DataFrame(columns=FIELD_COLUMNS) if fields is None else fields[FIELD_COLUMNS]
    to_display(fields).to_csv(files['fields'], index=False)
    with open(files['meta'], 'w', encoding='utf-8') as f:
        json.dump(dict(generator=GENERATOR, **{k: v for k, v in meta.items() if k != 'generator'}), f, indent=2,
                  default=str)
    return files


def is_report_file(path: str) -> bool:
    """True if `path` is a file written by `export_experiment` (also by earlier versions without marker).

    HTML and JSON files are recognised by their generator marker (or the title / keys of earlier versions), CSV files
    by their first column names.
    """
    name = os.path.basename(path)
    if name not in REPORT_FILES.values() or not os.path.isfile(path):
        return False
    try:
        with open(path, encoding='utf-8') as f:
            head = f.read(4096)
    except (OSError, UnicodeDecodeError):
        return False
    if name == REPORT_FILES['html']:
        return f'<meta name="generator" content="{GENERATOR}">' in head or '<title>Light exposure history' in head
    if name == REPORT_FILES['meta']:
        try:
            with open(path, encoding='utf-8') as f:
                content = json.load(f)
        except (OSError, ValueError):
            return False
        return isinstance(content, dict) and (
                content.get('generator') == GENERATOR or {'experiment', 'gaps', 'n_recordings'} <= set(content))
    first_cols = dict(events=EVENT_COLUMNS[:3], prior=PRIOR_COLUMNS[:3], fields=FIELD_COLUMNS[:3])
    for k, cols in first_cols.items():
        if name == REPORT_FILES[k]:
            return head.split('\n', 1)[0].strip().split(',')[:3] == cols
    return False


def check_report_dir(out_dir: str, exists: str = 'skip') -> bool:
    """Check whether a report can be written to `out_dir`.

    Parameters
    ----------
    out_dir : str
        Report folder.
    exists : str
        What to do if report files (`REPORT_FILES`) exist in `out_dir`: 'error' (raise `FileExistsError`), 'skip'
        (warn, return False) or 'overwrite'. 'overwrite' replaces only files that are recognised as report files
        (`is_report_file`); if any of the file names is taken by another file, `FileExistsError` is raised and nothing
        is written. Other files in `out_dir` are never touched.

    Returns
    -------
    bool
        True if the report can be written.
    """
    if exists not in EXISTS_OPTIONS:
        raise ValueError(f"exists={exists!r}, must be one of {EXISTS_OPTIONS}")
    if os.path.exists(out_dir) and not os.path.isdir(out_dir):
        raise FileExistsError(f"Report folder {out_dir} is a file.")
    existing = [os.path.join(out_dir, f) for f in REPORT_FILES.values() if os.path.lexists(os.path.join(out_dir, f))]
    if len(existing) == 0:
        return True
    if exists == 'error':
        raise FileExistsError(f"Report exists in {out_dir}: {[os.path.basename(f) for f in existing]}. "
                              f"Use exists='skip' or exists='overwrite'.")
    if exists == 'skip':
        warnings.warn(f"Report exists in {out_dir}, skipped. Use exists='overwrite' to replace it.")
        return False
    foreign = [f for f in existing if os.path.islink(f) or not is_report_file(f)]
    if foreign:
        raise FileExistsError(f"Not overwriting {foreign}: not recognised as exposure history report file(s).")
    return True


def read_csv(out_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read the files of `write_csv`; `unknown` and `n/a` become NaN."""
    na = [UNKNOWN, NOT_APPLICABLE]
    events = pd.read_csv(os.path.join(out_dir, 'exposure_events.csv'), na_values=na, keep_default_na=False)
    prior = pd.read_csv(os.path.join(out_dir, 'prior_exposure.csv'), na_values=na, keep_default_na=False)
    for df in (events, prior):
        for col in ('t_start', 't_end'):
            if col in df:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        if 'incomplete' in df:
            df['incomplete'] = df['incomplete'].fillna('').astype(str)
    with open(os.path.join(out_dir, 'experiment_meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    return events, prior, meta


def write_nwb(nwbfile, events: pd.DataFrame, meta: Mapping | None = None, name: str = 'light_exposure_history',
              t_ref: datetime | None = None, this_field: str | None = None):
    """Add the events as a `TimeIntervals` table to an NWB file (needs `pynwb`).

    `start_time`/`stop_time` are seconds since `t_ref` (default: the first event, as `t_start_rel_s`); NaN if
    unknown. Missing text values are `unknown`/`n/a` as in the CSV, missing numbers NaN. `meta` is stored as JSON in
    the description. `this_field`: add a boolean column `is_this_field` (e.g. for one NWB file per field).
    """
    from pynwb.epoch import TimeIntervals

    disp = to_display(events)
    offset = 0.
    if t_ref is not None and events['t_start'].notna().any():
        offset = (events['t_start'].dropna().min() - t_ref).total_seconds()
    start = pd.to_numeric(events['t_start_rel_s'], errors='coerce').to_numpy(dtype=float) + offset
    stop = pd.to_numeric(events['t_end_rel_s'], errors='coerce').to_numpy(dtype=float) + offset

    description = 'Light exposure history (laser scans and stimulator), see djimaging.utils.exposure_history.'
    if meta is not None:
        description += ' meta=' + json.dumps(dict(meta), default=str)
    table = TimeIntervals(name=name, description=description)
    cols = [c for c in EVENT_COLUMNS if c not in ('t_start_rel_s', 't_end_rel_s')]
    numeric = set(NUMERIC_EVENT_COLUMNS)
    for c in cols:
        table.add_column(name=c, description=c)
    if this_field is not None:
        table.add_column(name='is_this_field', description=f'event at field {this_field}')
    for i in range(len(events)):
        row = {}
        for c in cols:
            if c in numeric:
                row[c] = float(events[c].iloc[i]) if _notna(events[c].iloc[i]) else np.nan
            else:
                row[c] = str(disp[c].iloc[i])
        if this_field is not None:
            row['is_this_field'] = bool(events['field'].iloc[i] == this_field)
        table.add_row(start_time=start[i], stop_time=stop[i], **row)
    nwbfile.add_time_intervals(table)
    return table


def read_nwb(nwbfile, name: str = 'light_exposure_history') -> tuple[pd.DataFrame, dict]:
    """Events and meta from an NWB file written with `write_nwb`. Times are relative (`t_start_rel_s`)."""
    table = nwbfile.get_time_intervals(name) if hasattr(nwbfile, 'get_time_intervals') else nwbfile.intervals[name]
    df = table.to_dataframe().reset_index(drop=True)
    df = df.rename(columns=dict(start_time='t_start_rel_s', stop_time='t_end_rel_s'))
    df = df.replace({UNKNOWN: np.nan, NOT_APPLICABLE: np.nan})
    df['incomplete'] = df['incomplete'].fillna('').astype(str)
    meta = {}
    if ' meta=' in table.description:
        meta = json.loads(table.description.split(' meta=', 1)[1])
    return df, meta


def render_html(events: pd.DataFrame, prior: pd.DataFrame | None, meta: Mapping, path: str | None = None,
                fields: pd.DataFrame | None = None, image_cmaps: Mapping[str, str] | None = None) -> str:
    """Self-contained HTML page: header with setup and gaps, timeline per field, field map (if `fields` is given),
    event and prior-exposure tables.

    Works with the output of `build_events`, `read_csv` or `read_nwb` (uses `t_start_rel_s`/`t_end_rel_s`).
    `fields`: output of `build_fields`; `image_cmaps`: colormap per channel name (default `DEFAULT_IMAGE_CMAPS`).
    Writes to `path` if given (without checks, see `export_experiment`) and returns the HTML.
    """
    title = f"Light exposure history {meta.get('experiment', '')}".strip()
    gaps = meta.get('gaps') or experiment_gaps(events, meta)
    info_keys = ['experiment', 'setupid', 'stimulator_id', 'stimulator_projection', 'stimulator_color_map',
                 'stimulator_confidence', 'stimulator_reason', 'stimulator_calibration', 'imaging_setup_id',
                 'clock_offset_s', 'n_stims_logged', 'n_stims_matched', 'n_recordings']
    info = ''.join(f"<tr><th>{_e(k)}</th><td>{_e(meta.get(k, UNKNOWN) if meta.get(k) is not None else UNKNOWN)}"
                   f"</td></tr>" for k in info_keys)
    parts = [
        _HTML_HEAD.replace('__TITLE__', _e(title)).replace('__GENERATOR__', GENERATOR),
        f"<h1>{_e(title)}</h1>",
        "<section><h2>Setup</h2><table class='kv'>", info, "</table></section>",
        "<section class='gaps'><h2>Gaps</h2><ul>", ''.join(f"<li>{_e(g)}</li>" for g in gaps), "</ul></section>",
        _clock_section(events, meta),
        "<section><h2>Timeline</h2>", _timeline_note(meta), _timeline_key(events), _timeline_svg(events), _LEGEND,
        "</section>",
    ]
    if fields is not None and len(fields) > 0:
        parts.append(_fields_section(fields, image_cmaps))
    if prior is not None and len(prior) > 0:
        parts += ["<section><h2>Exposure before each recording</h2>",
                  "<p class='note'>Seconds of laser scanning and stimulation before the recording started. "
                  "Dose = mean LED input (0-255) x s. <code>*</code>: position taken from the next recording.</p>",
                  _html_table(to_display(prior.drop(columns=['t_start'], errors='ignore'))), "</section>"]
    shown = [c for c in EVENT_COLUMNS if c in events and c not in ('t_start', 't_end')]
    parts += ["<section><h2>Events</h2>", _html_table(to_display(events[shown])), "</section>",
              _files_section(meta), _HTML_TAIL]
    page = '\n'.join(parts)
    if path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(page)
    return page


def export_experiment(out_dir: str, events: pd.DataFrame, meta: Mapping, html: bool = True,
                      fields: pd.DataFrame | None = None, exists: str = 'skip',
                      image_cmaps: Mapping[str, str] | None = None) -> dict | None:
    """Write CSV, JSON and (optionally) HTML of one experiment to `out_dir`.

    Parameters
    ----------
    out_dir : str
        Report folder, e.g. `<experiment folder>/exposure_history` (see `exposure_history_dj.report_dir_next_to_ini`).
    events, meta : see `build_events`.
    html : bool
        Also write the HTML report.
    fields : pd.DataFrame | None
        Output of `build_fields` (field map in the HTML report, `fields.csv`).
    exists : str
        'error', 'skip' (default) or 'overwrite' if a report exists in `out_dir`, see `check_report_dir`. Only report
        files are ever overwritten, never other files.
    image_cmaps : Mapping | None
        Colormap per channel name for the field images.

    Returns
    -------
    dict | None
        The file paths; None if skipped.
    """
    if not check_report_dir(out_dir, exists=exists):
        return None
    meta = dict(meta)
    meta['gaps'] = experiment_gaps(events, meta)
    prior = summarize_prior_exposure(events)
    files = write_csv(out_dir, events, prior, meta, fields=fields)
    if html:
        files['html'] = os.path.join(out_dir, REPORT_FILES['html'])
        render_html(events, prior, meta, path=files['html'], fields=fields, image_cmaps=image_cmaps)
    return files


def experiment_folder_name(key: Mapping) -> str:
    """Folder name of an experiment, e.g. `2020-01-30_1_Name`."""
    return '_'.join(str(key[k]) for k in ('date', 'exp_num', 'experimenter') if k in key)


# ----------------------------------------------------------------------------------------------------------------------
# HTML helpers
# ----------------------------------------------------------------------------------------------------------------------
_HTML_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="__GENERATOR__">
<title>__TITLE__</title>
<style>
:root { --bg:#fff; --fg:#1d1d1f; --muted:#666; --line:#ddd; --laser:#c0392b; --led:#2e6fd8; --unk:#f6e7b0;
        --head:#f4f4f6; --resp:#d97706; --struct:#7c3aed; --landmark:#555; }
@media (prefers-color-scheme: dark) { :root { --bg:#16171a; --fg:#e8e8ea; --muted:#9a9aa0; --line:#33343a;
        --laser:#ff6b5b; --led:#6aa1ff; --unk:#5a4b14; --head:#202126; --resp:#fbbf24; --struct:#b794f6;
        --landmark:#bbb; } }
body { background:var(--bg); color:var(--fg); font:14px/1.4 system-ui, sans-serif; margin:0; padding:16px; }
h1 { font-size:20px; } h2 { font-size:16px; margin-top:28px; }
table { border-collapse:collapse; font-size:12px; } th, td { border:1px solid var(--line); padding:2px 6px; }
th { background:var(--head); position:sticky; top:0; cursor:pointer; white-space:nowrap; }
td.unknown { background:var(--unk); } td.na { color:var(--muted); }
.kv th { text-align:left; cursor:default; position:static; }
.scroll { overflow:auto; max-height:70vh; max-width:100%; }
.clock { border-left:4px solid var(--led); padding-left:10px; } .clock .shift { font-size:16px; }
.warn { color:var(--laser); }
.tkey { font-size:12px; margin:4px 0 8px; } .tkey span { margin-right:12px; white-space:nowrap; }
svg text.bl { fill:#fff; font-size:9px; pointer-events:none; } svg text.bl.on { fill:var(--fg); }
svg text.bl.out { fill:var(--fg); stroke:var(--bg); stroke-width:3px; paint-order:stroke; }
.gaps li { margin:2px 0; } .note { color:var(--muted); font-size:12px; }
svg text { fill:var(--fg); font-size:11px; } .legend span { margin-right:16px; font-size:12px; }
.sw { display:inline-block; width:14px; height:10px; margin-right:4px; vertical-align:middle; }
.maps { display:flex; flex-wrap:wrap; gap:16px; } .maps figure { margin:0; flex:1 1 420px; max-width:640px; }
.maps figcaption { font-size:12px; color:var(--muted); }
svg .grid { stroke:var(--line); stroke-width:1; } svg .lab { font-size:10px; }
svg .ret { font-size:9px; fill:var(--muted); }
svg text.lm { fill:var(--landmark); stroke:var(--bg); stroke-width:3px; paint-order:stroke; }
.gallery { display:flex; flex-wrap:wrap; gap:10px; }
.card { border:3px solid var(--line); border-radius:4px; padding:6px; font-size:11px; max-width:320px; }
.card.response { border-color:var(--resp); } .card.structure { border-color:var(--struct); border-style:dashed; }
.card.landmark { border-color:var(--landmark); border-style:dotted; }
.card img { width:140px; height:auto; image-rendering:pixelated; margin-right:4px; vertical-align:top; }
.card .ttl { font-weight:600; font-size:12px; } .card .noimg { color:var(--muted); }
.card img.thumb { width:44px; margin:0 2px 2px 0; }
textarea.paths { display:block; width:100%; box-sizing:border-box; margin:6px 0 10px; font:12px ui-monospace, monospace;
                 background:var(--head); color:var(--fg); border:1px solid var(--line); white-space:pre; }
</style></head><body>"""

_HTML_TAIL = """<script>
document.querySelectorAll('table.sortable th').forEach((th, i) => th.addEventListener('click', () => {
  const tb = th.closest('table').tBodies[0], asc = th.dataset.asc !== '1';
  const rows = Array.from(tb.rows), key = r => r.cells[i].textContent;
  rows.sort((a, b) => { const x = key(a), y = key(b), nx = parseFloat(x), ny = parseFloat(y);
    const c = (!isNaN(nx) && !isNaN(ny)) ? nx - ny : x.localeCompare(y); return asc ? c : -c; });
  th.dataset.asc = asc ? '1' : '0'; rows.forEach(r => tb.appendChild(r));
}));
</script></body></html>"""

_LEGEND = ("<div class='legend'><span><i class='sw' style='background:var(--laser)'></i>laser scan</span>"
           "<span><i class='sw' style='background:var(--led)'></i>stimulus (simultaneous recording)</span>"
           "<span><i class='sw' style='background:none;border:1px dashed var(--led)'></i>stimulus, position from "
           "next recording</span><span><i class='sw' style='background:var(--led);opacity:.4'></i>unlisted"
           "</span></div>")


def _timeline_note(meta: Mapping) -> str:
    offset = _float(meta.get('clock_offset_s'))
    if not meta.get('has_stim_log'):
        return "<p class='note'>Time 0: first event. Stimuli from file names, drawn at their recording.</p>"
    if offset is None:
        return "<p class='note warn'>Time 0: first event. Logged stimuli are NOT aligned (QDSpy clock).</p>"
    return (f"<p class='note'>Time 0: first event (ScanM clock). Logged stimuli are drawn at QDSpy time "
            f"<b>{_e(_fmt_shift(offset))}</b> (estimated, see Clock alignment).</p>")


def _abbreviation_candidates(name: str) -> list[str]:
    """Short codes for a stimulus or recording name, preferred first (the bars of the timeline are narrow).

    Words are split by `name_words`; numbers are kept. Several words: their initials, first without all-caps
    words such as 'RGC' ('RGC_MovingBar' -> 'MB', then 'RMB'). One word: kept if at most 3 characters ('DN'), else
    its first 2, then 3 letters ('Chirp' -> 'Ch', 'Chi'; 'Noise_RGC' -> 'No').
    """
    words = name_words(name) or [name]
    digits = ''.join(w for w in words if w.isdigit())
    letters = [w for w in words if not w.isdigit()] or [name]
    content = [w for w in letters if not (len(w) > 1 and w.isupper())] or letters
    cands = []
    for ws in (content, letters):
        if len(ws) == 1:
            w = ws[0]
            cands += [w + digits] if len(w) <= 3 else [w[0].upper() + w[1] + digits, w[0].upper() + w[1:3] + digits]
        else:
            cands.append(''.join(w[0].upper() for w in ws) + digits)
    return _unique(cands)


def _abbreviations(names: Iterable[str], priority: Iterable[str] = ()) -> dict[str, str]:
    """Unique short code for each name: names in `priority` first, then names that are their own code, each taking
    the first free candidate of `_abbreviation_candidates`, else the first candidate with a number ('MB~2')."""
    priority = set(priority)
    # The name itself is the last sort key: `set` order of tied names (e.g. 'Chirp'/'chirp') is hash-seeded
    names = sorted(set(names), key=lambda n: (n not in priority, _abbreviation_candidates(n)[0] != n, n.lower(), n))
    out, used = {}, set()
    for name in names:
        cands = _abbreviation_candidates(name)
        code = next((c for c in cands if c not in used), None)
        k = 2
        while code is None:
            code = f"{cands[0]}~{k}" if f"{cands[0]}~{k}" not in used else None
            k += 1
        used.add(code)
        out[name] = code
    return out


def _bar_label(e: Mapping) -> str | None:
    """Name shown in a timeline bar: recordings: stimulus part of the file name (or the recording kind); stimuli:
    the QDSpy stimulus file (or the file-name token if not in the log)."""
    name = e.get('stimulus')
    if not _notna(name) and e.get('event') == 'laser_scan':
        name = e.get('kind') if e.get('kind') not in (None, UNKNOWN, 'response') else None
    return str(name) if _notna(name) else None


_LOGGED_TIME_SOURCES = ('qdspy+offset', 'qdspy_unaligned')


def _timeline_codes(events: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Abbreviations of the bar names per event type. Stimuli from the QDSpy log get their code before stimuli
    known only from a file name ('RGC_MovingBar' -> 'MB', a file-name token 'MB' -> 'MB~2')."""
    records = events.to_dict('records')
    out = {}
    for ev in ('laser_scan', 'led_stimulus'):
        recs = [e for e in records if e['event'] == ev]
        names = [n for n in (_bar_label(e) for e in recs) if n]
        logged = [_bar_label(e) for e in recs if e.get('time_source') in _LOGGED_TIME_SOURCES]
        out[ev] = _abbreviations(names, priority=[n for n in logged if n])
    return out


def _timeline_key(events: pd.DataFrame) -> str:
    """Explains the abbreviations in the timeline bars."""
    rows = []
    all_codes = _timeline_codes(events)
    for event, color, what in [('laser_scan', 'laser', 'Recordings (stimulus part of the file name, else kind)'),
                               ('led_stimulus', 'led', 'Stimuli (QDSpy stimulus file)')]:
        codes = all_codes[event]
        if not codes:
            continue
        items = ' '.join(f"<span><code style='color:var(--{color})'>{_e(c)}</code> {_e(n)}</span>"
                         if c != n else f"<span><code style='color:var(--{color})'>{_e(c)}</code></span>"
                         for n, c in sorted(codes.items(), key=lambda x: x[1].lower()))
        rows.append(f"<div><b>{what}:</b> {items}</div>")
    if not rows:
        return ''
    return ("<div class='tkey'>" + ''.join(rows) + "<div class='note'>Names are shown in or next to a bar if there is "
            "room, always in its tooltip.</div></div>")


def _timeline_svg(events: pd.DataFrame) -> str:
    t0 = pd.to_numeric(events['t_start_rel_s'], errors='coerce')
    t1 = pd.to_numeric(events['t_end_rel_s'], errors='coerce')
    if t0.notna().sum() == 0:
        return "<p class='note'>No event with a known time.</p>"
    fields = _unique([str(f) for f in events['field'] if _notna(f)])
    lanes = fields + [UNKNOWN]
    t_max = float(np.nanmax(np.concatenate([t0.to_numpy(dtype=float), t1.to_numpy(dtype=float)])))
    t_max = max(t_max, 1.)
    records = events.to_dict('records')
    codes = _timeline_codes(events)
    lane_h, left, width, bar_h, char_w = 34, 90, 1000, 12, 5.5  # char_w: approx. width of a 9 px character
    height = lane_h * len(lanes) + 30
    # Drawn at its natural size (not stretched to the page width), so that the text matches the rest of the report
    out = [f"<div class='scroll'><svg viewBox='0 0 {left + width + 10} {height}' width='{left + width + 10}' "
           f"height='{height}' role='img' aria-label='timeline'>"]
    for i, lane in enumerate(lanes):
        y = i * lane_h
        out.append(f"<text x='4' y='{y + 20}'>{_e(lane)}</text>"
                   f"<line x1='{left}' x2='{left + width}' y1='{y + lane_h}' y2='{y + lane_h}' "
                   f"stroke='var(--line)'/>")
    bars = []  # (y, x, w, solid, code)
    for e, a, b in zip(records, t0, t1):
        if pd.isna(a):
            continue
        b = a if pd.isna(b) else b
        lane = lanes.index(str(e['field'])) if _notna(e.get('field')) else len(lanes) - 1
        x = left + a / t_max * width
        w = max((b - a) / t_max * width, 1.5)
        laser = e['event'] == 'laser_scan'
        y = lane * lane_h + (3 if laser else 4 + bar_h)
        tip = _e(f"{e['event']} {e.get('rec_name') or ''} {e.get('stimulus') or ''} "
                 f"[{a / 60:.1f}-{b / 60:.1f} min] {e.get('incomplete') or ''}")
        solid = True
        if laser:
            style = "fill='var(--laser)'"
        elif e.get('position_source') == 'next_recording':
            style, solid = "fill='none' stroke='var(--led)' stroke-dasharray='3 2'", False
        elif e.get('listed') == 'unlisted':
            style, solid = "fill='var(--led)' fill-opacity='0.4'", False
        else:
            style = "fill='var(--led)'"
        out.append(f"<rect x='{x:.1f}' y='{y}' width='{w:.1f}' height='{bar_h}' {style}><title>{tip}</title></rect>")
        label = _bar_label(e)
        bars.append((y, x, w, solid, codes[e['event']].get(label) if label else None))

    # Labels: inside the bar if it fits (white on solid bars), else into the free space up to the next bar of the
    # same row (with a halo), else none (the name is in the tooltip)
    for y, x, w, solid, code in bars:
        if not code:
            continue
        text_w = len(code) * char_w + 2
        if text_w <= w:
            cls = 'bl' if solid else 'bl on'
        else:
            next_x = min([x2 for y2, x2, *_ in bars if y2 == y and x2 > x + 0.5] + [left + width + 10])
            if text_w > next_x - x - 1:
                continue
            cls = 'bl out'
        out.append(f"<text class='{cls}' x='{x + 2:.1f}' y='{y + bar_h - 3}'>{_e(code)}</text>")
    n_ticks = 6
    for k in range(n_ticks + 1):
        t = t_max * k / n_ticks
        x = left + t / t_max * width
        out.append(f"<text x='{x:.0f}' y='{height - 6}' text-anchor='middle'>{t / 60:.0f} min</text>")
    out.append("</svg></div>")
    return ''.join(out)


_FIELD_NOTE = (
    "Stage positions (absx/absy of ScanM) of all recorded fields. Border: <span style='color:var(--resp)'>solid = "
    "response</span> (at least one response recording), <span style='color:var(--struct)'>dashed = structure only"
    "</span>. Image: stack average of the Field table, else of one recording read from file (time median; max "
    "projection for z-stacks). Images are drawn with the x index along +absx and the y index along +absy (as "
    "<code>Field.plot1</code>); the scan angle is ignored and the orientation relative to the stage is not verified. "
    "xz scans are drawn as lines. Retinal positions (D/V: dorsal/ventral, N/T: nasal/temporal) are shown if known. "
    "<span style='color:var(--landmark)'>Landmarks</span> (recordings that are not fields, see the aliases in "
    "UserInfo): optic disc, outline and other structural recordings (e.g. blood vessel tiles) are drawn with their "
    "scan area and image (dotted border), one label per series, the optic disc centre as a circle (OD); the outline "
    "is drawn as a dashed polygon "
    "through the centres of its recordings in recording order. If there are landmarks, a second map shows only the "
    "fields and the optic disc.")


def _fields_section(fields: pd.DataFrame, image_cmaps: Mapping[str, str] | None = None) -> str:
    cmaps = dict(DEFAULT_IMAGE_CMAPS, **(image_cmaps or {}))
    images = fields['images'] if 'images' in fields else [None] * len(fields)
    channels = sorted({ch for imgs in images if isinstance(imgs, Mapping) for ch in imgs})
    uris = [{ch: _png_data_uri(img, cmaps.get(ch, 'gray')) for ch, img in imgs.items()}
            if isinstance(imgs, Mapping) else {} for imgs in images]
    maps = []
    is_landmark = ~fields['status'].isin(FIELD_ROW_STATUSES).to_numpy()
    keep = ~fields['status'].isin(['outline', 'landmark']).to_numpy()  # second map: fields and optic disc centre
    for ch in (channels or [None]):
        caption = ch or 'scan areas'
        maps.append(f"<figure>{_field_map_svg(fields, uris, ch)}<figcaption>{_e(caption)}"
                    f"{', with landmarks' if is_landmark.any() else ''}</figcaption></figure>")
        if is_landmark.any() and not is_landmark.all():
            svg = _field_map_svg(fields[keep], [u for u, k in zip(uris, keep) if k], ch, od_area=False)
            maps.append(f"<figure>{svg}<figcaption>{_e(caption)}, fields only</figcaption></figure>")
    shown = [c for c in FIELD_COLUMNS if c in fields and c != 't_first']
    return ''.join([
        "<section><h2>Fields</h2>", f"<p class='note'>{_FIELD_NOTE}</p>",
        "<div class='maps'>", *maps, "</div>",
        "<h3>Field and landmark images</h3>", _field_gallery(fields, uris, channels),
        "<h3>Field table</h3>", _html_table(to_display(fields[shown])), "</section>"])


def _retinal_text(row: Mapping) -> str:
    vd, tn = row.get('ventral_dorsal_pos_um'), row.get('temporal_nasal_pos_um')
    if not (_notna(vd) and _notna(tn)):
        return ''
    return f"{'D' if vd >= 0 else 'V'} {abs(vd):.0f} µm, {'N' if tn >= 0 else 'T'} {abs(tn):.0f} µm"


def _field_tip(row: Mapping) -> str:
    parts = [f"{row['field']} ({row['status']})"]
    if _notna(row.get('x_um')) and _notna(row.get('y_um')):
        parts.append(f"stage x={row['x_um']:.0f} y={row['y_um']:.0f} z={_fmt(row.get('z_um'))} µm")
    if _retinal_text(row):
        parts.append(f"retina: {_retinal_text(row)} ({row.get('retinal_source')})")
    if _notna(row.get('angle_deg')) and row['angle_deg'] != 0:
        parts.append(f"scan angle {row['angle_deg']:.4g} deg (not drawn)")
    parts.append(f"recordings: {row.get('rec_names')}")
    if row.get('image_rec'):
        parts.append(f"image: {row['image_rec']} ({row.get('image_source') or 'none'})")
    if row.get('image_issue'):
        parts.append(f"image issue: {row['image_issue']}")
    return '\n'.join(parts)


def _nice_step(span: float, n: int = 5) -> float:
    raw = max(span / n, 1e-9)
    mag = 10 ** np.floor(np.log10(raw))
    return float(min((m * mag for m in (1, 2, 5, 10) if m * mag >= raw), default=10 * mag))


def _field_map_svg(fields: pd.DataFrame, uris: list[dict], ch: str | None, max_w: float = 600.,
                   max_h: float = 600., od_area: bool = True) -> str:
    rows = [(r, u) for r, u in zip(fields.to_dict('records'), uris) if _notna(r['x_um']) and _notna(r['y_um'])]
    if len(rows) == 0:
        return "<p class='note'>No field with a known position.</p>"
    has_area = [od_area or r['status'] != 'optic_disc' for r, _ in rows]  # od_area=False: optic disc centre only
    half_w = [(_float(r['width_um']) or 0.) / 2 if f else 0. for (r, _), f in zip(rows, has_area)]
    half_h = [(_float(r['height_um']) or 0.) / 2 if f else 0. for (r, _), f in zip(rows, has_area)]
    xs, ys = [r['x_um'] for r, _ in rows], [r['y_um'] for r, _ in rows]
    x0, x1 = min(x - w for x, w in zip(xs, half_w)), max(x + w for x, w in zip(xs, half_w))
    y0, y1 = min(y - h for y, h in zip(ys, half_h)), max(y + h for y, h in zip(ys, half_h))
    pad = max(0.08 * max(x1 - x0, y1 - y0), 50.)
    x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
    scale = min(max_w / (x1 - x0), max_h / (y1 - y0))
    left, bottom, top = 50, 34, 8
    w_px, h_px = (x1 - x0) * scale, (y1 - y0) * scale

    def px(x):
        return left + (x - x0) * scale

    def py(y):
        return top + (y1 - y) * scale

    out = [f"<svg viewBox='0 0 {left + w_px + 10:.0f} {top + h_px + bottom:.0f}' width='100%' role='img' "
           f"aria-label='field map {_e(ch or '')}'>"]
    step = _nice_step(max(x1 - x0, y1 - y0))
    for t in np.arange(np.ceil(x0 / step) * step, x1, step):
        out.append(f"<line class='grid' x1='{px(t):.1f}' x2='{px(t):.1f}' y1='{top}' y2='{top + h_px:.1f}'/>"
                   f"<text class='lab' x='{px(t):.1f}' y='{top + h_px + 12:.1f}' text-anchor='middle'>"
                   f"{t + 0.:.0f}</text>")  # + 0.: no '-0'
    for t in np.arange(np.ceil(y0 / step) * step, y1, step):
        out.append(f"<line class='grid' x1='{left}' x2='{left + w_px:.1f}' y1='{py(t):.1f}' y2='{py(t):.1f}'/>"
                   f"<text class='lab' x='{left - 4}' y='{py(t) + 3:.1f}' text-anchor='end'>{t + 0.:.0f}</text>")
    out.append(f"<text x='{left + w_px / 2:.1f}' y='{top + h_px + 28:.1f}' text-anchor='middle'>absx [µm]</text>"
               f"<text x='12' y='{top + h_px / 2:.1f}' text-anchor='middle' "
               f"transform='rotate(-90 12 {top + h_px / 2:.1f})'>absy [µm]</text>")

    # Drawing order: landmark tiles below, then the outline, the fields, the optic disc and the landmark labels
    items = list(zip(rows, half_w, half_h))
    tiles = [it for it in items if it[0][0]['status'] in ('optic_disc', 'outline', 'landmark')]
    for (r, u), hw, hh in tiles:
        tip = f"<title>{_e(_field_tip(r))}</title>"
        cx, cy = px(r['x_um']), py(r['y_um'])
        if hw > 0 and hh > 0:
            x, y, w, h = cx - hw * scale, cy - hh * scale, 2 * hw * scale, 2 * hh * scale
            img = (f"<image href='{u[ch]}' x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' "
                   f"preserveAspectRatio='none' style='image-rendering:pixelated'/>") if ch in u else ''
            out.append(f"<g>{img}<rect x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' fill='none' "
                       f"stroke='var(--landmark)' stroke-width='1' stroke-dasharray='1 2'/>{tip}</g>")
        else:
            out.append(f"<g><circle cx='{cx:.1f}' cy='{cy:.1f}' r='3' fill='none' stroke='var(--landmark)' "
                       f"stroke-width='2'/>{tip}</g>")

    # Outline: in recording order (as `OutlineAbs`: the numbers of the recordings follow the retinal edge)
    for label in _unique(r['field'] for (r, _), *_ in items if r['status'] == 'outline'):
        pts = _unique((r['x_um'], r['y_um']) for (r, _), *_ in items
                      if r['status'] == 'outline' and r['field'] == label)
        if len(pts) > 1:
            shape = 'polygon' if len(pts) > 2 else 'polyline'
            pts = ' '.join(f"{px(x):.1f},{py(y):.1f}" for x, y in pts)
            out.append(f"<{shape} points='{pts}' fill='none' stroke='var(--landmark)' stroke-width='1.5' "
                       f"stroke-dasharray='4 3'/>")

    for (r, u), hw, hh in items:
        tip = f"<title>{_e(_field_tip(r))}</title>"
        cx, cy = px(r['x_um']), py(r['y_um'])
        if r['status'] not in FIELD_ROW_STATUSES:
            continue
        color = 'var(--resp)' if r['status'] == 'response' else 'var(--struct)'
        dash = '' if r['status'] == 'response' else " stroke-dasharray='4 2'"
        if hw > 0 and hh > 0:
            x, y, w, h = cx - hw * scale, cy - hh * scale, 2 * hw * scale, 2 * hh * scale
            img = (f"<image href='{u[ch]}' x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' "
                   f"preserveAspectRatio='none' style='image-rendering:pixelated'/>") if ch in u else ''
            out.append(f"<g>{img}<rect x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' fill='none' "
                       f"stroke='{color}' stroke-width='2'{dash}/>{tip}</g>")
            y_lab = y - 3
        elif hw > 0:  # xz scan: line along x
            out.append(f"<g><line x1='{cx - hw * scale:.1f}' x2='{cx + hw * scale:.1f}' y1='{cy:.1f}' y2='{cy:.1f}' "
                       f"stroke='{color}' stroke-width='4'{dash}/>{tip}</g>")
            y_lab = cy - 5
        else:  # unknown scan area
            out.append(f"<g><rect x='{cx - 4:.1f}' y='{cy - 4:.1f}' width='8' height='8' fill='none' "
                       f"stroke='{color}' stroke-width='2'{dash}/>{tip}</g>")
            y_lab = cy - 7
        out.append(f"<text class='lab' x='{cx:.1f}' y='{y_lab:.1f}' text-anchor='middle'>{_e(r['field'])}</text>")
        if _retinal_text(r):
            y_ret = (cy + hh * scale + 10) if hh > 0 else cy + 12
            out.append(f"<text class='ret' x='{cx:.1f}' y='{y_ret:.1f}' text-anchor='middle'>"
                       f"{_e(_retinal_text(r))}</text>")

    for (r, _), _hw, _hh in items:
        if r['status'] == 'optic_disc':
            cx, cy = px(r['x_um']), py(r['y_um'])
            out.append(f"<g><circle cx='{cx:.1f}' cy='{cy:.1f}' r='6' fill='none' stroke='var(--landmark)' "
                       f"stroke-width='2'/><title>{_e(_field_tip(r))}</title></g>"
                       f"<text class='lab' x='{cx + 8:.1f}' y='{cy + 3:.1f}'>OD</text>")

    # One label per landmark series, above its topmost recording
    for status in ('outline', 'landmark'):
        series = [(r, hh) for (r, _), _hw, hh in tiles if r['status'] == status]
        for label in _unique(r['field'] for r, _ in series):
            members = [(r, hh) for r, hh in series if r['field'] == label]
            x_mean = float(np.mean([r['x_um'] for r, _ in members]))
            y_top = max(r['y_um'] + hh for r, hh in members)
            text = f"{label} ({status}, n={len(members)})"
            out.append(f"<text class='lab lm' x='{px(x_mean):.1f}' y='{py(y_top) - 4:.1f}' "
                       f"text-anchor='middle'>{_e(text)}</text>")
    out.append("</svg>")
    return ''.join(out)


def _field_gallery(fields: pd.DataFrame, uris: list[dict], channels: list[str]) -> str:
    cards = []
    for r, u in zip(fields.to_dict('records'), uris):
        if r['status'] not in ('response', 'structure'):
            continue
        imgs = ''.join(f"<img src='{u[ch]}' alt='{_e(r['field'])} {_e(ch)}' title='{_e(ch)}'>"
                       for ch in channels if ch in u)
        if not imgs:
            imgs = f"<div class='noimg'>no image{': ' + _e(r['image_issue']) if r.get('image_issue') else ''}</div>"
        has_pos = _notna(r['x_um']) and _notna(r['y_um'])
        pos = f"stage x={r['x_um']:.0f}, y={r['y_um']:.0f}, z={_fmt(r['z_um'])} µm" if has_pos else \
            'stage position unknown'
        ret = f"<br>retina: {_e(_retinal_text(r))}" if _retinal_text(r) else ''
        cards.append(
            f"<div class='card {r['status']}' title='{_e(_field_tip(r))}'><div class='ttl'>{_e(r['field'])}</div>"
            f"{r['status']}, {_e(r['scan_type'] or UNKNOWN)}, {r['n_response']} response / "
            f"{r['n_structure']} other recording(s)<br>{_e(pos)}{ret}<br>{imgs}</div>")
    cards += _landmark_cards(fields, uris, channels)
    return f"<div class='gallery'>{''.join(cards)}</div>" if cards else "<p class='note'>No field.</p>"


def _landmark_cards(fields: pd.DataFrame, uris: list[dict], channels: list[str], max_thumbs: int = 12) -> list[str]:
    """One card per landmark series (rows with the same status and `field` label): number of recordings, stage
    range and thumbnails of the first channel with an image."""
    records = [(r, u) for r, u in zip(fields.to_dict('records'), uris) if r['status'] not in FIELD_ROW_STATUSES]
    cards = []
    for status in ('optic_disc', 'outline', 'landmark'):
        series = [(r, u) for r, u in records if r['status'] == status]
        for label in _unique(r['field'] for r, _ in series):
            members = [(r, u) for r, u in series if r['field'] == label]
            xs = [r['x_um'] for r, _ in members if _notna(r['x_um'])]
            ys = [r['y_um'] for r, _ in members if _notna(r['y_um'])]
            if xs and ys:
                pos = (f"stage x={min(xs):.0f}..{max(xs):.0f}, y={min(ys):.0f}..{max(ys):.0f} µm" if len(members) > 1
                       else f"stage x={xs[0]:.0f}, y={ys[0]:.0f}, z={_fmt(members[0][0]['z_um'])} µm")
            else:
                pos = 'stage position unknown'
            ch = next((c for c in channels if any(c in u for _, u in members)), None)
            thumbs = ''.join(f"<img class='thumb' src='{u[ch]}' alt='{_e(r['rec_names'])}' "
                             f"title='{_e(r['rec_names'])}'>" for r, u in members[:max_thumbs] if ch in u)
            if len(members) > max_thumbs and thumbs:
                thumbs += f"<span class='noimg'>+{len(members) - max_thumbs} more</span>"
            names = [r['rec_names'] for r, _ in members]
            recs = names[0] if len(names) == 1 else f"{names[0]} .. {names[-1]}"
            issues = _unique(r['image_issue'] for r, _ in members if r.get('image_issue'))
            issue = f"<div class='noimg'>{len(issues)} image issue(s): {_e(issues[0])}</div>" if issues else ''
            cards.append(
                f"<div class='card landmark'><div class='ttl'>{_e(label)}</div>"
                f"{status.replace('_', ' ')}, {len(members)} recording(s): {_e(recs)}<br>{_e(pos)}<br>{thumbs}"
                f"{issue}</div>")
    return cards


def _png_data_uri(img, cmap: str = 'gray', gamma: float = 0.5) -> str:
    """PNG data URI of a 2D image (x, y): x to the right, y up; 5-99 percentile normalisation and gamma."""
    from matplotlib import image as mpl_image

    im = np.asarray(img, dtype=float)
    finite = np.isfinite(im)
    if finite.any():
        vmin, vmax = np.percentile(im[finite], [5, 99])
        im = np.clip((im - vmin) / (vmax - vmin if vmax > vmin else 1.), 0, 1) ** gamma
    im = np.where(finite, im, 0.)
    buf = io.BytesIO()
    mpl_image.imsave(buf, np.flipud(im.T), cmap=cmap, vmin=0, vmax=1, format='png')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def _files_section(meta: Mapping) -> str:
    """Experiment folder and all recording files of `meta['files']` (table and one path per line, for copying)."""
    files = list(meta.get('files') or [])
    header_path = meta.get('header_path')
    if not files and not header_path:
        return ''
    paths = [str(header_path)] if header_path else []
    paths += [str(f[k]) for f in files for k in ('smp_file', 'smh_file', 'h5_file') if _notna(f.get(k))]
    paths += [os.path.join(str(header_path), str(f)) if header_path else str(f)
              for f in meta.get('unscanned_files') or []]
    table = pd.DataFrame(files, columns=['field', 'rec_name', 'kind', 'smp_file', 'smh_file', 'h5_file'])
    return ''.join([
        "<section><h2>Files</h2>",
        f"<p class='note'>Experiment folder: <code>{_e(header_path or UNKNOWN)}</code>. All paths, one per line "
        f"(experiment folder, recording files, unregistered ScanM files):</p>",
        "<button type='button' onclick=\"const t=document.getElementById('paths');t.select();"
        "navigator.clipboard?navigator.clipboard.writeText(t.value):document.execCommand('copy');\">Copy</button>",
        f"<textarea id='paths' class='paths' readonly rows='{min(max(len(paths), 2), 20)}' "
        f"onclick='this.select()'>{_e(chr(10).join(paths))}</textarea>",
        _html_table(table.astype(object).where(table.notna(), NOT_APPLICABLE)) if len(table) > 0 else '',
        "</section>"])


def _html_table(df: pd.DataFrame) -> str:
    head = ''.join(f"<th>{_e(c)}</th>" for c in df.columns)
    body = []
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            cls = " class='unknown'" if v == UNKNOWN else (" class='na'" if v == NOT_APPLICABLE else '')
            cells.append(f"<td{cls}>{_e(_fmt(v))}</td>")
        body.append(f"<tr>{''.join(cells)}</tr>")
    return (f"<div class='scroll'><table class='sortable'><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></div>")


# ----------------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------------
def _e(v) -> str:
    return html.escape(str(v), quote=True)


def _fmt(v) -> str:
    if v is None:
        return UNKNOWN
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    return str(v)


def _notna(v) -> bool:
    if v is None:
        return False
    try:
        return not bool(pd.isna(v))
    except (TypeError, ValueError):
        return True


def _float(v) -> float | None:
    return float(v) if _notna(v) else None


def _bool(v) -> bool | None:
    return bool(v) if _notna(v) else None


def _mul(a, b) -> float | None:
    return float(a) * float(b) if (_notna(a) and _notna(b)) else None


def _listed_label(listed, kind) -> str | None:
    if kind is not None and kind != 'response':
        return NOT_APPLICABLE
    if listed is None:
        return None
    return 'listed' if listed else 'unlisted'


def _seconds_of_day(value) -> float | None:
    if not _notna(value):
        return None
    if isinstance(value, (timedelta, pd.Timedelta)):
        return value.total_seconds()
    if isinstance(value, (datetime, time)):
        return value.hour * 3600 + value.minute * 60 + value.second + value.microsecond / 1e6
    raise TypeError(f"Unsupported time type {type(value)}")


def _rel_s(t, t0) -> float | None:
    if t is None or t0 is None or pd.isna(t):
        return None
    return (pd.Timestamp(t) - pd.Timestamp(t0)).total_seconds()


def _clipped_dur(e: dict, t_rec) -> float:
    if not _notna(e.get('dur_s')):
        return np.nan
    end = e['t_start'] + timedelta(seconds=float(e['dur_s']))
    return max(0., (min(end, t_rec) - e['t_start']).total_seconds())


def _sort_events(events: pd.DataFrame) -> pd.DataFrame:
    order = {'laser_scan': 0, 'led_stimulus': 1}
    keys = [(t is None or pd.isna(t), t if (t is not None and not pd.isna(t)) else datetime.max, order[ev])
            for t, ev in zip(events['t_start'], events['event'])]
    idx = sorted(range(len(keys)), key=lambda i: keys[i])
    return events.iloc[idx]


def _unique(values: Iterable) -> list:
    seen, out = set(), []
    for v in values:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out
