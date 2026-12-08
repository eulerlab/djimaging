"""
Stimulator delay measured from the light artifact of chirp recordings.

The stimulus light reaches the PMT while the scanner is in the line offset and the retrace. These pixels are cropped
away in the pipeline, but the raw `.smp` file has them: their mean per scan line is the light artifact, a copy of the
displayed light at line precision, on the clock of the recorded responses.

Only the two full-contrast steps of the chirp are used, which are the same in all chirp scripts (QDSpy `Chirp.py`
and the older QDS2 `Chirp.py` of setup 2): trigger 1 at frame 0 (dark), ON step at frame 120, trigger 2 (marker) at
frame 300 = OFF step. Per repetition, the step edges are the mid-level crossings of the artifact (smoothed over 3
frames, which cancels the beat between line sampling and the projector's bit planes):
- `lat_off_ms`: OFF edge minus trigger 2. Directly measured, independent of the frame rate.
- `lat_on_ms`: ON edge minus (trigger 1 + 120 frames), frame duration from the trigger interval (300 frames).
Both are the stimulator delay as djimaging uses it: the time added to the triggers (`Stimulator.stimulator_delay_ms`).

A recording is *reliable* if its repetitions agree (no jumps by a projector frame between repetitions) and the ON
and OFF step agree (frames displayed regularly between trigger 1 and 2). Recordings with frame jumps cannot be aligned
by one delay; they are kept with their `issue`.

Validation (2026-12): setup 2, 2014-10-22: 61-66 ms (chirp model fit of the same files: 64-67 ms); setup 2,
2016-05-30: ~99 ms (photodiode: 100 ms). Resolution: about one scan line (2 ms for 64 x 64 scans; a line has the time
stamp of its start, as in djimaging). Caveat: the projector shows its LEDs one after another within a frame and the
PMT channel sees mostly one of them; a photodiode measurement of another LED can differ by a few ms.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from djimaging.utils.scanm import read_utils  # noqa: F401  (import first to avoid a circular import)
from djimaging.utils.scanm import read_smp_utils, wparams_utils

ON_FRAME = 120  # first frame of the ON step after trigger 1
OFF_FRAME = 300  # frame of trigger 2 = OFF step
MAX_JITTER_MS = 6.  # max. spread of the OFF-step delay over repetitions (below half a projector frame)
MAX_ON_OFF_MS = 6.  # max. difference of ON- and OFF-step delay
MIN_REPS = 3


def artifact_columns(wparams: dict) -> np.ndarray:
    """x-pixels of the uncropped line that hold the light artifact: line offset (left) and retrace (right), without
    the transition pixel at the start of the retrace."""
    n_x = int(wparams['user_dxpix'])
    n_left = int(wparams['user_nxpixlineoffs'])
    n_right = int(wparams['user_npixretrace'])
    cols = np.r_[0:n_left, n_x - n_right + 1:n_x]
    if cols.size == 0:
        raise ValueError("No line offset / retrace pixels: no light artifact")
    return cols


def load_light_artifact(smp_file, trigger_threshold: int = 20_000) -> dict:
    """Light artifact (one value per scan line), line times and trigger times (no stimulator delay) of an .smp file."""
    wparams, raw_file = read_smp_utils.load_wparams(str(smp_file))
    stack_full = raw_file.getData(ch=0, crop=False).T.astype(float)  # (x_full, y, frames)
    trace = stack_full[artifact_columns(wparams)].mean(axis=0).T.flatten()  # frame by frame, line by line
    line_dur = wparams['realpixdur'] * 1e-6 * wparams['user_dxpix']
    times = np.arange(trace.size) * line_dur
    trigger_stack = raw_file.getData(ch=2, crop=True).T
    triggertimes, _ = wparams_utils.compute_triggers_from_wparams(
        trigger_stack, wparams, stimulator_delay=0., threshold=trigger_threshold)
    return dict(trace=trace, times=times, triggertimes=np.asarray(triggertimes), line_dur=line_dur)


def _crossing(t, y, dark_win, light_win, search_win):
    """Time of the first crossing of the mid level between the median in dark_win and in light_win (linear
    interpolation between samples), searched in search_win; also the step size and the noise (SD in dark_win).
    The direction (ON or OFF) follows from which window comes first."""
    dark = np.median(y[(t >= dark_win[0]) & (t < dark_win[1])])
    light = np.median(y[(t >= light_win[0]) & (t < light_win[1])])
    noise = np.std(y[(t >= dark_win[0]) & (t < dark_win[1])])
    step = light - dark
    lvl = (dark + light) / 2
    s = np.flatnonzero((t >= search_win[0]) & (t < search_win[1]))
    passed = y[s] > lvl if dark_win[0] < light_win[0] else y[s] < lvl
    if step <= 0 or not passed.any():
        return np.nan, step, noise
    i = s[np.argmax(passed)]
    if i == s[0]:
        return t[i], step, noise
    frac = (lvl - y[i - 1]) / (y[i] - y[i - 1]) if y[i] != y[i - 1] else 0.
    return t[i - 1] + frac * (t[i] - t[i - 1]), step, noise


def chirp_step_latencies(art: dict, n_frames_smooth: int = 3, dt: float = 0.0005,
                         trig_gap_s: tuple = (4.6, 5.4)) -> pd.DataFrame:
    """Stimulator delay at the ON and OFF step of every chirp repetition of one recording.

    Repetitions are the trigger pairs (trigger 1, trigger 2) that are `trig_gap_s` apart (nominal 5 s) and fully
    recorded around the steps. Returns one row per repetition: rep, t_trig1, frame_ms (from the trigger interval),
    lat_on_ms, lat_off_ms, snr_on, snr_off (step size / SD of the dark level).
    """
    tt, t_all, y_all = art['triggertimes'], art['times'], art['trace']
    rows = []
    i = 0
    while i < len(tt) - 1:
        t1, t2 = tt[i], tt[i + 1]
        if not trig_gap_s[0] <= t2 - t1 <= trig_gap_s[1]:
            i += 1
            continue
        i += 2
        if t1 + 0.8 < t_all[0] or t2 + 2.6 > t_all[-1]:
            continue  # steps not fully recorded
        fd = (t2 - t1) / OFF_FRAME
        g = np.arange(0.8, (t2 - t1) + 2.6, dt)
        y = np.interp(g, t_all - t1, y_all)
        n = max(int(round(n_frames_smooth * fd / dt)), 1)
        y = np.convolve(y, np.ones(n) / n, mode='same')
        t_on_nom = ON_FRAME * fd
        # ON: dark before (marker frame at 0 excluded), light until the OFF step
        t_on, step_on, noise_on = _crossing(g, y, (t_on_nom - 0.9, t_on_nom - 0.1), (t_on_nom + 0.5, t2 - t1 - 0.3),
                                            (t_on_nom - 0.1, t_on_nom + 0.4))
        # OFF (at trigger 2): light before, dark for 3 s after
        g2 = g - (t2 - t1)
        t_off, step_off, noise_off = _crossing(g2, y, (0.5, 2.5), (-2.5, -0.1), (-0.1, 0.4))
        rows.append(dict(rep=len(rows), t_trig1=t1, frame_ms=1e3 * fd, lat_on_ms=1e3 * (t_on - t_on_nom),
                         lat_off_ms=1e3 * t_off, snr_on=step_on / max(noise_on, 1e-12),
                         snr_off=step_off / max(noise_off, 1e-12)))
    return pd.DataFrame(rows, columns=['rep', 't_trig1', 'frame_ms', 'lat_on_ms', 'lat_off_ms', 'snr_on', 'snr_off'])


def file_issue(n_reps_used: int, lat_on_ms: float, lat_off_ms: float, lat_off_range_ms: float,
               error: str | None = None, max_jitter_ms: float = MAX_JITTER_MS, max_on_off_ms: float = MAX_ON_OFF_MS,
               min_reps: int = MIN_REPS) -> str | None:
    """Why a recording is not reliable (None: reliable). See the module docstring."""
    if isinstance(error, str) and error:
        return error if error.startswith('error') else f'error: {error}'
    if not n_reps_used or n_reps_used < min_reps:
        return f'{int(n_reps_used or 0)} repetitions'
    if lat_off_range_ms > max_jitter_ms:
        return f'jitter {lat_off_range_ms:.0f} ms'
    if abs(lat_on_ms - lat_off_ms) > max_on_off_ms:
        return f'ON-OFF {lat_on_ms - lat_off_ms:+.0f} ms'
    return None


def measure_file(smp_file, min_snr: float = 5., **kwargs) -> dict:
    """Median stimulator delay of one chirp recording (repetitions with a step SNR below `min_snr` are dropped).

    Returns n_reps, n_reps_used, lat_on_ms, lat_off_ms, frame_ms, lat_off_range_ms, snr_off, error (None if ok),
    reliable and issue.
    """
    out = dict(n_reps=0, n_reps_used=0, lat_on_ms=np.nan, lat_off_ms=np.nan, frame_ms=np.nan,
               lat_off_range_ms=np.nan, snr_off=np.nan, error=None)
    try:
        reps = chirp_step_latencies(load_light_artifact(smp_file), **kwargs)
    except Exception as e:  # unreadable file, no artifact pixels, ...
        out['error'] = f"{type(e).__name__}: {e}"[:200]
    else:
        good = reps[(reps.snr_on >= min_snr) & (reps.snr_off >= min_snr)]
        out.update(n_reps=len(reps), n_reps_used=len(good))
        if len(good):
            out.update(lat_on_ms=float(good.lat_on_ms.median()), lat_off_ms=float(good.lat_off_ms.median()),
                       frame_ms=float(good.frame_ms.median()),
                       lat_off_range_ms=float(good.lat_off_ms.max() - good.lat_off_ms.min()),
                       snr_off=float(good.snr_off.median()))
        else:
            out['error'] = 'no repetition with clear steps'
    out['issue'] = file_issue(out['n_reps_used'], out['lat_on_ms'], out['lat_off_ms'], out['lat_off_range_ms'],
                              out['error'])
    out['reliable'] = out['issue'] is None
    return out


def raw_file_of(h5_file, raw_data_dir: str) -> str | None:
    """The .smp file of the same recording as an .h5 file (case-insensitive):
    `<exp>/<pre_data_dir>/SMP_<name>.h5` -> `<exp>/<raw_data_dir>/<name>.smp`. None if there is none."""
    name, ext = os.path.splitext(os.path.basename(str(h5_file)))
    if ext.lower() == '.smp':
        return str(h5_file)
    name = name[4:] if name.lower().startswith('smp_') else name
    raw_dir = os.path.join(os.path.dirname(os.path.dirname(str(h5_file))), raw_data_dir)
    if not os.path.isdir(raw_dir):
        return None
    for f in os.listdir(raw_dir):
        f_name, f_ext = os.path.splitext(f)
        if f_ext.lower() == '.smp' and f_name.lower() == name.lower():
            return os.path.join(raw_dir, f)
    return None


def experiment_delays(df_files: pd.DataFrame, exp_pk: list) -> pd.DataFrame:
    """Per experiment: median delay over its reliable recordings (`lat_off_ms`) and over all recordings with a result
    (`lat_off_all_ms`, lower confidence). df_files: one row per recording with exp_pk, reliable, lat_off_ms,
    lat_on_ms and the columns of the assigned stimulator (stimulator_id, setupid, stimulator_delay_ms)."""
    stim_cols = [c for c in ['stimulator_id', 'setupid', 'stimulator_delay_ms'] if c in df_files]
    counts = df_files.groupby(exp_pk + stim_cols, dropna=False).agg(
        n_files=('reliable', 'size'), n_reliable=('reliable', 'sum')).reset_index()
    rel = df_files[df_files.reliable.astype(bool)].groupby(exp_pk).agg(
        lat_off_ms=('lat_off_ms', 'median'), lat_on_ms=('lat_on_ms', 'median'),
        lat_off_min_ms=('lat_off_ms', 'min'), lat_off_max_ms=('lat_off_ms', 'max')).reset_index()
    alls = df_files[df_files.lat_off_ms.notnull()].groupby(exp_pk).agg(
        lat_off_all_ms=('lat_off_ms', 'median')).reset_index()
    out = counts.merge(rel, on=exp_pk, how='left').merge(alls, on=exp_pk, how='left')
    if 'stimulator_delay_ms' in out:
        out['diff_ms'] = out['lat_off_ms'] - out['stimulator_delay_ms']
    return out


def stimulator_estimates(df_exp: pd.DataFrame, min_experiments: int = 3, max_iqr_ms: float = 4.) -> pd.DataFrame:
    """One proposed delay per stimulator: median over its experiments with a reliable measurement.

    df_exp: output of `experiment_delays` (with stimulator columns and `date`). proposed_ms is the rounded median;
    `ok` if at least `min_experiments` experiments were measured and their interquartile range is at most
    `max_iqr_ms` (else the period may contain a change, or the recordings are too noisy). measured_all_ms /
    iqr_all_ms: the same from all recordings with a result (lower confidence; the only estimate for periods whose
    recordings all jump by projector frames). diff_ms = measured - table; positive: the table delay is too short.
    """
    if len(df_exp) == 0:
        return df_exp
    rows = []
    for (stimulator_id, setupid, table_ms), d in df_exp.groupby(
            ['stimulator_id', 'setupid', 'stimulator_delay_ms'], dropna=False):
        m = d.dropna(subset=['lat_off_ms'])
        a = d.lat_off_all_ms.dropna()
        q25, q50, q75 = np.percentile(m.lat_off_ms, [25, 50, 75]) if len(m) else (np.nan,) * 3
        a25, a50, a75 = np.percentile(a, [25, 50, 75]) if len(a) else (np.nan,) * 3
        rows.append(dict(
            stimulator_id=stimulator_id, setupid=setupid, table_ms=table_ms, n_experiments=len(d),
            n_measured=len(m), n_files=int(d.n_files.sum()), n_reliable_files=int(d.n_reliable.sum()),
            first_date=d.date.min(), last_date=d.date.max(),
            measured_ms=q50, iqr_ms=q75 - q25, min_ms=m.lat_off_ms.min(), max_ms=m.lat_off_ms.max(),
            proposed_ms=float(np.round(q50)) if len(m) else np.nan, diff_ms=q50 - table_ms,
            n_measured_all=len(a), measured_all_ms=a50, iqr_all_ms=a75 - a25,
            ok=bool(len(m) >= min_experiments and (q75 - q25) <= max_iqr_ms)))
    return pd.DataFrame(rows).sort_values(['setupid', 'first_date']).reset_index(drop=True)
