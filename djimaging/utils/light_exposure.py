"""Light exposure per ROI: how much UV LED, green LED and laser light reached each ROI, and when.

Built on the exposure events of an experiment (`exposure_history.build_events`): every laser scan and every stimulus
of the stimulator, with time, stage position and certainty. This module adds the space component: which ROIs a scan
or a stimulus reached, and at which level.

Units (relative, no calibration): LED levels are the stimulator input values (0..255) per LED; the laser is 0 or 1
(the ROI is in the scanned area or not). Doses are levels x seconds.

Stimulus light maps
-------------------
A stimulus is represented by its time-averaged level map (`stimulus_light_maps.npz`, R, G, B in 0..255, 50 um bins,
1200 x 1200 um around the stimulus center, QDSpy screen frame: columns along screen +x, rows along screen -y), made
from the QDSpy exports of QDSpy-stimuli-Documentation (`build_light_maps`; checked with the moving bar export: 0 deg
moves along -y, 90 deg along -x, as `stimulator.MB_CONVENTIONS`). Which map a stimulus has is in
`stimulus_light_levels.csv` (matched by QDSpy file name, Stimulus name, or a pattern on the stimulus part of the file
name). The R, G, B channels are mapped to the LEDs with the color map of the stimulator (`Stimulator.color_map`).

Levels of a stimulus (`level_source`):
- `export`: from the QDSpy export of the stimulus.
- `compiled`: from the compiled QDSpy script of the setup (`qdspy.compiled_stimulus.compiled_light_map`), for
  stimuli without an export (only the footprint is stored, as these scripts are not all public).
- `export_scaled`: a variant of an exported stimulus that only differs in size (e.g. 300 um chirp).
- `export_similar`: one of several exported stimuli (e.g. a MouseCam movie of unknown version): estimate = mean,
  bounds = min and max of the candidates.
- `default`: unknown stimulus (a logged stimulus or the stimulus part of a file name not in the table, e.g.
  `OJB35`): 50% (127.5) of both LEDs in an 800 x 800 um square; bounds 0 and 255 within the whole 1200 x 1200 um
  window.
- `unclear`: the stimulus part of a file name that matches the `not_a_stimulus` pattern (e.g. `GCL0`, `stack`), i.e.
  may not be a stimulus at all: estimate 0, bounds as `default`. A logged stimulus is never `unclear`.
- `none`: no stimulus (e.g. `nostim`): 0.
The time between stimuli is assumed dark.

Space
-----
The stimulus is projected through the objective, so it is centered on the stage position at its time plus the
stimulator offset (`Stimulator.offset_relx_um`, `offset_rely_um`), and ROIs of neighboring fields are often inside.
ROIs are given by their stage position (field `absx`, `absy`, `absz` plus the ROI position in the field). The
estimate is the map value at the ROI; the bounds are the minimum and maximum within the position uncertainty of the
stimulus center (`POSITION_RADIUS_UM`), over the candidate maps and color maps. The estimate uses the stimulator
orientation (`screen_x_axis`, `screen_y_axis`); if that is not certain (stimulator confidence below high, or unknown),
the bounds cover all 8 orientations (rotations by 90 deg and flips). Maps that do not change under these
(`orientation_invariant`: disks, moving bar over 8 directions, the default square) get `geometry_source='symmetric'`,
and the stimulator orientation does not lower their confidence. A stimulus whose position comes from the next
recording has a lower bound of 0 (the stage may have been elsewhere).

Laser: a scan reaches an ROI if the ROI is in the scanned area. The orientation of the scan area is not used: the
estimate is 1 inside the inscribed square (side = the shorter side), the upper bound 1 inside the circumscribed circle.
In depth, the estimate needs the ROI within `LASER_DZ_UM` of the scan plane (z stacks: of the scanned depth range);
out-of-plane scans of the same area (IPL scans, z stacks) have an upper bound of 1. xz scans: estimate 0, upper bound
1 within half the scan width.

Certainty: each ROI segment has the sources of its time, position, level and geometry, a `confidence` (high, medium,
low; the worst of them) and the bounds `*_lo`, `*_hi` next to the estimate `*_est`.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from djimaging.utils import stimulator as stim_utils

DATA_DIR = os.path.join(os.path.dirname(__file__), 'qdspy')
MAPS_FILE = os.path.join(DATA_DIR, 'stimulus_light_maps.npz')
LEVELS_FILE = os.path.join(DATA_DIR, 'stimulus_light_levels.csv')

MAP_BIN_UM = 50.
MAP_SIZE_UM = 1200.
EXPORT_PIXEL_UM = 10.
MAX_LEVEL = 255.
DEFAULT_LEVEL = 127.5
DEFAULT_SIZE_UM = 800.

LASER_DZ_UM = 10.
LASER_UNKNOWN_RADIUS_UM = 200.  # upper bound of the reach of a scan with unknown size
POSITION_RADIUS_UM = {'simultaneous_recording': 30., 'next_recording': 100.}  # uncertainty of the stimulus center
ROI_MARGIN_UM = 5.  # uncertainty of the ROI position (lower bound of the laser)

CHANNELS = ('uv', 'green', 'laser')
LEVEL_SOURCES = ('export', 'compiled', 'export_scaled', 'export_similar', 'default', 'unclear', 'none')
KNOWN_COLOR_MAPS = ('R:none, G:green, B:UV', 'R:UV, G:green, B:none')  # setup 1, setup 3

ROI_SEGMENT_COLUMNS = [
    'event_idx', 'event', 't_start', 't_end', 't_start_rel_s', 't_end_rel_s', 'dur_s', 'stimulus', 'stim_name',
    'rec_name', 'uv_est', 'uv_lo', 'uv_hi', 'green_est', 'green_lo', 'green_hi', 'laser_est', 'laser_lo', 'laser_hi',
    'time_source', 'position_source', 'level_source', 'geometry_source', 'confidence']

# Maps of `stimulus_light_maps.npz`: QDSpy export (relative to the `stimuli` folder of QDSpy-stimuli-Documentation) or
# a synthetic map ('disk' of a diameter with the center value of an exported map, 'square' with a level).
MAP_SOURCES = {
    'chirp_1000': dict(export='Chirp/QDSpyExport/v2/RGC_Chirp.npz'),
    'chirp_800': dict(export='Chirp/QDSpyExport/RGC_Chirp_800um_60Hz_10um_pixels.npz'),
    'chirp_300': dict(disk_um=300., like='chirp_1000'),
    'chirp_100': dict(disk_um=100., like='chirp_1000'),
    'chirp_interleaved': dict(export='ChirpInterleaved/QDSpyExport/Chirp_Interleaved_60Hz_10um_pixels.npz'),
    'csl': dict(export='ContrastSaturationLocal/QDSpyExport/Contrast_saturation_60Hz_10um_pixels.npz'),
    'noise': dict(export='DenseNoiseAndShiftyNoise/QDSpyExport/RGC_Noise_60Hz_10um_pixels.npz'),
    'shifty_noise': dict(export='DenseNoiseAndShiftyNoise/QDSpyExport/RGC_Noise_shifty_b10um_60Hz_10um_pixels.npz'),
    'movingbar': dict(export='MovingBar/QDSpyExport/v2/RGC_MovingBar.npz'),
    'ds': dict(export='MovingBar/QDSpyExport/v2/DS.npz'),
    'spots': dict(export='SpotsSize/QDSpyExport/SpotsSize_60Hz_10um_pixels.npz'),
    'blue_cs': dict(export='CenterSurroundBlueOrGreen/QDSpyExport/BlueCS_5Hz_60Hz_10um_pixels.npz'),
    'green_cs': dict(export='CenterSurroundBlueOrGreen/QDSpyExport/GreenCS_5Hz_60Hz_10um_pixels.npz'),
    'mousecam_v1': dict(export='MouseCam/QDSpyExport/MouseCam_Right_V1_seq00_60Hz_10um_pixels.npz'),
    'mousecam_v2': dict(export='MouseCam/QDSpyExport/MouseCam_Right_V2_seq00_60Hz_10um_pixels.npz'),
    'mousecam_v2new': dict(export='MouseCam/QDSpyExport/MouseCam_Right_V2-new_seq00_60Hz_10um_pixels.npz'),
    'default': dict(square_um=DEFAULT_SIZE_UM, level=DEFAULT_LEVEL),
    'max': dict(square_um=MAP_SIZE_UM, level=MAX_LEVEL),
}


# ----------------------------------------------------------------------------------------------------------------------
# Stimulus light maps
# ----------------------------------------------------------------------------------------------------------------------
def build_light_maps(stimuli_dir: str, out_file: str | None = MAPS_FILE, bin_um: float = MAP_BIN_UM) -> dict:
    """Time-averaged R, G, B maps (0..255) of all `MAP_SOURCES`, binned to `bin_um`, from the QDSpy exports in
    `stimuli_dir` (the `stimuli` folder of QDSpy-stimuli-Documentation). Saved to `out_file` (None: not saved)."""
    n_px = int(round(MAP_SIZE_UM / EXPORT_PIXEL_UM))
    full = {}
    for name, src in MAP_SOURCES.items():
        if 'export' in src:
            data = np.load(os.path.join(stimuli_dir, src['export']))['data']  # (frames, rows, cols, rgb)
            if data.shape[1:3] != (n_px, n_px):
                raise ValueError(f"{name}: export of {data.shape[1:3]} pixels, expected {n_px}")
            full[name] = data.sum(axis=0, dtype=np.float64) / data.shape[0]  # no float copy of the movie
    for name, src in MAP_SOURCES.items():
        if 'disk_um' in src:
            ref = full[src['like']]
            full[name] = _shape_mask(n_px, src['disk_um'], 'disk')[..., None] * ref[n_px // 2, n_px // 2]
        elif 'square_um' in src:
            full[name] = _shape_mask(n_px, src['square_um'], 'square')[..., None] * np.full(3, src['level'])
    factor = int(round(bin_um / EXPORT_PIXEL_UM))
    maps = {k: v.reshape(n_px // factor, factor, n_px // factor, factor, 3).mean(axis=(1, 3)).astype(np.float32)
            for k, v in full.items()}
    if out_file is not None:
        if os.path.isfile(out_file):  # keep maps not built here (`compiled`)
            old, old_bin = load_light_maps(out_file)
            if old_bin == bin_um:
                maps = {**{k: v for k, v in old.items() if k not in maps}, **maps}
        np.savez_compressed(out_file, bin_um=np.float32(bin_um), **maps)
        _MAPS_CACHE.pop(out_file, None)
    return maps


def _shape_mask(n_px: int, size_um: float, shape: str) -> np.ndarray:
    c = (np.arange(n_px) - (n_px - 1) / 2) * EXPORT_PIXEL_UM
    yy, xx = np.meshgrid(c, c, indexing='ij')
    if shape == 'disk':
        return (xx ** 2 + yy ** 2 <= (size_um / 2) ** 2).astype(float)
    return ((np.abs(xx) <= size_um / 2) & (np.abs(yy) <= size_um / 2)).astype(float)


_MAPS_CACHE: dict = {}


def load_light_maps(file: str = MAPS_FILE) -> tuple[dict[str, np.ndarray], float]:
    """Maps {name: (rows, cols, 3) float32} and their bin size in um."""
    if file not in _MAPS_CACHE:
        with np.load(file) as d:
            _MAPS_CACHE[file] = ({k: d[k] for k in d.files if k != 'bin_um'}, float(d['bin_um']))
    return _MAPS_CACHE[file]


def load_light_levels(file: str = LEVELS_FILE) -> pd.DataFrame:
    """The stimulus table: one row per stimulus with `stimulus`, `match_file_name`, `match_stim_name`,
    `match_pattern`, `maps` (';'-separated candidates), `level_source`, `note`."""
    df = pd.read_csv(file, dtype=str, keep_default_na=False, comment='#')
    unknown = set(df['level_source']) - set(LEVEL_SOURCES)
    if unknown:
        raise ValueError(f"{file}: unknown level_source {unknown}")
    return df


def match_stimulus(levels: pd.DataFrame, file_name: str | None = None, stim_name: str | None = None,
                   logged: bool = True) -> dict:
    """The row of `levels` for a stimulus: by QDSpy file name (or the stimulus part of a file name), then Stimulus
    name, then pattern (on the file name). Not matched: `default` (a logged stimulus, or the stimulus part of the name
    of a response recording, e.g. `OJB35`). A logged stimulus is never `unclear` (the log shows that something was
    shown). Returns {'stimulus', 'maps': [names], 'level_source'}."""
    def names(cell):
        return {s.strip().lower() for s in str(cell).split(';') if s.strip()}

    fn = str(file_name).strip().lower() if _notna(file_name) else None
    sn = str(stim_name).strip().lower() if _notna(stim_name) else None
    for col, value in (('match_file_name', fn), ('match_stim_name', sn)):
        if value is None:
            continue
        for row in levels.to_dict('records'):
            if value in names(row[col]):
                return _match_row(row, logged)
    if fn is not None:
        for row in levels.to_dict('records'):
            if row['match_pattern'] and re.fullmatch(row['match_pattern'], fn, flags=re.IGNORECASE):
                return _match_row(row, logged)
    return dict(stimulus=None, maps=['default'], level_source='default')


def _match_row(row: Mapping, logged: bool = False) -> dict:
    if logged and row['level_source'] == 'unclear':  # logged: a stimulus was shown
        return dict(stimulus=None, maps=['default'], level_source='default')
    maps = [m.strip() for m in row['maps'].split(';') if m.strip()]
    if row['level_source'] in ('default', 'unclear') and not maps:
        maps = ['default']
    return dict(stimulus=row['stimulus'], maps=maps, level_source=row['level_source'])


def parse_color_map(color_map: str | None) -> list[dict[str, list[int]]]:
    """LED channels of a color map, e.g. 'R:UV, G:green, B:none' -> [{'uv': [0], 'green': [1]}]. Unknown color map:
    the candidates of setup 1 and setup 3."""
    if not _notna(color_map) or 'uv' not in str(color_map).lower():
        return [parse_color_map(c)[0] for c in KNOWN_COLOR_MAPS]
    out = {'uv': [], 'green': []}
    for part in str(color_map).split(','):
        ch, _, led = part.partition(':')
        idx = 'RGB'.find(ch.strip().upper())
        led = led.strip().lower()
        if idx >= 0 and led in out:
            out[led].append(idx)
    return [out]


def led_maps(maps: Sequence[np.ndarray], color_map: str | None) -> list[dict[str, np.ndarray]]:
    """UV and green maps of each candidate map and color map."""
    out = []
    for m in maps:
        for cm in parse_color_map(color_map):
            out.append({led: m[..., idx].sum(axis=-1) if idx else np.zeros(m.shape[:2], np.float32)
                        for led, idx in cm.items()})
    return out


def screen_matrices(screen_x_axis: str | None, screen_y_axis: str | None) -> list[np.ndarray]:
    """Screen -> field matrix of the stimulator; unknown: all eight orthogonal ones."""
    if screen_x_axis in stim_utils.AXIS_TOKENS and screen_y_axis in stim_utils.AXIS_TOKENS:
        return [stim_utils.screen_to_field_matrix(screen_x_axis, screen_y_axis)]
    out = []
    for x in stim_utils.AXIS_TOKENS:
        for y in stim_utils.AXIS_TOKENS:
            if x[1] != y[1]:
                out.append(stim_utils.axes_to_matrix(x, y))
    return out


def sample_map(m: np.ndarray, bin_um: float, field_dx: np.ndarray, field_dy: np.ndarray,
               to_field: np.ndarray) -> np.ndarray:
    """Values of a map (screen frame) at offsets from the stimulus center given in the field frame (XCoord, YCoord);
    0 outside the map."""
    sx, sy = np.linalg.inv(to_field) @ np.vstack([np.ravel(field_dx), np.ravel(field_dy)])
    n_rows, n_cols = m.shape[:2]
    col = np.floor(sx / bin_um + n_cols / 2).astype(int)
    row = np.floor(-sy / bin_um + n_rows / 2).astype(int)
    inside = (col >= 0) & (col < n_cols) & (row >= 0) & (row < n_rows)
    out = np.zeros(col.shape, dtype=float)
    out[inside] = m[row[inside], col[inside]]
    return out.reshape(np.shape(field_dx))


def _disk_offsets(radius_um: float, step_um: float = 25.) -> np.ndarray:
    if radius_um <= 0:
        return np.zeros((1, 2))
    r = np.arange(-radius_um, radius_um + 1e-9, step_um)
    xx, yy = np.meshgrid(r, r)
    keep = xx ** 2 + yy ** 2 <= radius_um ** 2 + 1e-9
    return np.column_stack([xx[keep], yy[keep]])


# ----------------------------------------------------------------------------------------------------------------------
# Per ROI
# ----------------------------------------------------------------------------------------------------------------------
def stimulus_levels_at(dx: np.ndarray, dy: np.ndarray, match: Mapping, position_source: str | None,
                       color_map: str | None, screen_x_axis: str | None, screen_y_axis: str | None,
                       geometry: str = 'high', maps_file: str = MAPS_FILE) -> dict[str, np.ndarray]:
    """UV and green level (est, lo, hi) of a stimulus at ROIs with offsets (dx, dy) in um from the stimulus center
    (field frame). `geometry`: confidence of the stimulator orientation; if not 'high', the bounds cover all
    orientations. See the module docstring for the bounds."""
    dx, dy = np.asarray(dx, float), np.asarray(dy, float)
    n = dx.size
    out = {f'{c}_{b}': np.zeros(n) for c in ('uv', 'green') for b in ('est', 'lo', 'hi')}
    source = match['level_source']
    if source == 'none':
        return out
    all_maps, bin_um = load_light_maps(maps_file)
    cand = led_maps([all_maps[m] for m in match['maps']], color_map)
    hi_cand = led_maps([all_maps['max']], color_map) if source in ('default', 'unclear') else cand
    mats = screen_matrices(screen_x_axis, screen_y_axis)
    mats_bounds = mats if geometry == 'high' else screen_matrices(None, None)
    known_pos = position_source in POSITION_RADIUS_UM
    offsets = _disk_offsets(POSITION_RADIUS_UM.get(position_source, 0.))
    for led in ('uv', 'green'):
        est = np.mean([sample_map(c[led], bin_um, dx, dy, m) for c in cand for m in mats], axis=0) if known_pos \
            else np.zeros(n)
        lo_all, hi_all = [], []
        for c in hi_cand:
            for m in mats_bounds:
                vals = np.array([sample_map(c[led], bin_um, dx + ox, dy + oy, m) for ox, oy in offsets]) \
                    if known_pos else np.full((1, n), c[led].max())
                hi_all.append(vals.max(axis=0))
        for c in cand:
            for m in mats_bounds:
                vals = np.array([sample_map(c[led], bin_um, dx + ox, dy + oy, m) for ox, oy in offsets])
                lo_all.append(vals.min(axis=0))
        lo = np.min(lo_all, axis=0)
        if source in ('default', 'unclear') or position_source != 'simultaneous_recording':
            lo = np.zeros(n)
        if source == 'unclear':
            est = np.zeros(n)
        out[f'{led}_est'], out[f'{led}_lo'], out[f'{led}_hi'] = est, lo, np.maximum(np.max(hi_all, axis=0), est)
    return out


def laser_levels_at(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, scan_type: str | None, width_um,
                    height_um, depth_um, position_known: bool) -> dict[str, np.ndarray]:
    """Laser level (est, lo, hi; 0 or 1) of a scan at ROIs with offsets (dx, dy, dz) in um from the scan center."""
    dx, dy, dz = (np.asarray(v, float) for v in (dx, dy, dz))
    dist = np.hypot(dx, dy)
    w = _float(width_um)
    h = _float(height_um) or w
    d = _float(depth_um) or 0.
    zero = np.zeros(dx.shape)
    if w is None or not position_known:
        return dict(laser_est=zero, laser_lo=zero, laser_hi=(dist <= LASER_UNKNOWN_RADIUS_UM).astype(float))
    if scan_type == 'xz':
        return dict(laser_est=zero, laser_lo=zero, laser_hi=(dist <= w / 2).astype(float))
    half = min(w, h) / 2
    in_plane = np.abs(dz) <= LASER_DZ_UM + (d / 2 if scan_type == 'xyz' else 0.)
    inner = (np.abs(dx) <= half) & (np.abs(dy) <= half)
    inner_sure = (np.abs(dx) <= half - ROI_MARGIN_UM) & (np.abs(dy) <= half - ROI_MARGIN_UM)
    est = (inner & in_plane).astype(float)
    lo = (inner_sure & (np.abs(dz) <= LASER_DZ_UM)).astype(float)
    hi = (dist <= np.hypot(w, h) / 2 + ROI_MARGIN_UM).astype(float)
    return dict(laser_est=est, laser_lo=lo, laser_hi=np.maximum(hi, est))


def roi_segments(events: pd.DataFrame, rois: pd.DataFrame, meta: Mapping | None = None,
                 levels: pd.DataFrame | None = None, roi_cols: Sequence[str] | None = None,
                 maps_file: str = MAPS_FILE) -> pd.DataFrame:
    """Exposure of each ROI by each event (only rows where an upper bound is > 0).

    Parameters
    ----------
    events : pd.DataFrame
        Exposure events of one experiment (`exposure_history.build_events`).
    rois : pd.DataFrame
        One row per ROI with its stage position `x_um`, `y_um`, `z_um` (see `exposure_history_dj.fetch_roi_positions`)
        and identifying columns (`roi_cols`, default: all other columns).
    meta : Mapping | None
        Experiment meta (`exposure_history_dj.fetch_exposure_history`): `stimulator_color_map`,
        `stimulator_screen_x_axis`, `stimulator_screen_y_axis`, `stimulator_offset_relx_um`,
        `stimulator_offset_rely_um`, `stimulator_confidence`. Missing: unknown (bounds over all candidates).
    levels : pd.DataFrame | None
        Stimulus table (`load_light_levels`), default: the packaged one.

    Returns
    -------
    pd.DataFrame
        `roi_cols` + `ROI_SEGMENT_COLUMNS`, sorted by ROI and time.
    """
    meta = dict(meta or {})
    levels = load_light_levels() if levels is None else levels
    roi_cols = [c for c in rois.columns if c not in ('x_um', 'y_um', 'z_um')] if roi_cols is None else list(roi_cols)
    rx, ry, rz = (pd.to_numeric(rois[c], errors='coerce').to_numpy(float) for c in ('x_um', 'y_um', 'z_um'))
    off_x = _float(meta.get('stimulator_offset_relx_um')) or 0.
    off_y = _float(meta.get('stimulator_offset_rely_um')) or 0.
    color_map = meta.get('stimulator_color_map')
    sx_axis, sy_axis = meta.get('stimulator_screen_x_axis'), meta.get('stimulator_screen_y_axis')
    geometry = _geometry_source(meta)
    parts = []
    for idx, e in events.iterrows():
        if not _notna(e.get('t_start')) or not _notna(e.get('dur_s')):
            continue  # not placed in time: listed as a gap of the experiment (`exposure_history.experiment_gaps`)
        ex, ey, ez = (_float(e.get(k)) for k in ('x_um', 'y_um', 'z_um'))
        known = ex is not None and ey is not None
        dx = rx - ex if known else np.zeros(len(rois))
        dy = ry - ey if known else np.zeros(len(rois))
        dz = rz - ez if (known and ez is not None) else np.zeros(len(rois))
        vals = {f'{c}_{b}': np.zeros(len(rois)) for c in CHANNELS for b in ('est', 'lo', 'hi')}
        if e['event'] == 'laser_scan':
            vals.update(laser_levels_at(dx, dy, dz, e.get('scan_type'), e.get('scan_width_um'),
                                        e.get('scan_height_um'), e.get('scan_depth_um'), known))
            level_source, pos_source = 'none', 'recording' if known else 'unknown'
            geometry_used = 'n/a'
        else:
            logged = str(e.get('time_source')).startswith('qdspy')
            match = match_stimulus(levels, e.get('stimulus'), e.get('stim_name'), logged=logged)
            pos_source = e.get('position_source') if known else 'unknown'
            geometry_used = 'symmetric' if orientation_invariant(match['maps'], maps_file) else geometry
            vals.update(stimulus_levels_at(dx - off_x, dy - off_y, match, pos_source, color_map, sx_axis, sy_axis,
                                           'high' if geometry_used == 'symmetric' else geometry, maps_file))
            level_source = match['level_source']
        keep = np.max([vals[f'{c}_hi'] for c in CHANNELS], axis=0) > 0
        if not keep.any():
            continue
        part = rois.loc[keep, roi_cols].reset_index(drop=True)
        for k, v in vals.items():
            part[k] = v[keep]
        part['event_idx'] = idx
        for k in ('event', 't_start', 't_end', 't_start_rel_s', 't_end_rel_s', 'dur_s', 'stimulus', 'stim_name',
                  'rec_name', 'time_source'):
            part[k] = e.get(k)
        part['position_source'] = pos_source
        part['level_source'] = level_source
        is_led = e['event'] == 'led_stimulus'
        part['geometry_source'] = geometry_used
        part['confidence'] = _confidence(e.get('time_source'), pos_source, level_source,
                                         'high' if not is_led or geometry_used == 'symmetric' else geometry_used)
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=roi_cols + ROI_SEGMENT_COLUMNS)
    out = pd.concat(parts, ignore_index=True)[roi_cols + ROI_SEGMENT_COLUMNS]
    return out.sort_values(roi_cols + ['t_start'], kind='stable').reset_index(drop=True)


def orientation_invariant(map_names: Sequence[str], maps_file: str = MAPS_FILE, tol: float = 0.05) -> bool:
    """Whether the maps look the same after any rotation by 90 deg or flip (e.g. a disk or the moving bar over 8
    directions; not the noise rectangle): then the stimulator orientation does not matter. `tol`: largest
    difference relative to the maximum of the map."""
    all_maps, _ = load_light_maps(maps_file)
    for name in map_names:
        m = all_maps[name]
        peak = float(m.max())
        if peak <= 0:
            continue
        for variant in (np.rot90(m), np.swapaxes(m, 0, 1), m[::-1], m[:, ::-1]):
            if np.abs(variant - m).max() > tol * peak:
                return False
    return True


def _geometry_source(meta: Mapping) -> str:
    if not _notna(meta.get('stimulator_screen_x_axis')):
        return 'unknown'
    conf = meta.get('stimulator_confidence')
    return conf if conf in stim_utils.CONFIDENCE_LEVELS else 'medium'


def _confidence(time_source, position_source, level_source, geometry) -> str:
    levels = ['high']
    if time_source in (None, 'unknown', 'qdspy_unaligned') or not _notna(time_source):
        levels.append('low')
    if position_source == 'next_recording':
        levels.append('medium')
    elif position_source not in ('recording', 'simultaneous_recording'):
        levels.append('low')
    if level_source == 'export_similar':
        levels.append('medium')
    elif level_source in ('default', 'unclear'):
        levels.append('low')
    levels.append({'high': 'high', 'medium': 'medium'}.get(geometry, 'low'))
    return stim_utils.combine_confidence(*levels)


# ----------------------------------------------------------------------------------------------------------------------
# Summaries and timelines
# ----------------------------------------------------------------------------------------------------------------------
def prior_roi_exposure(segments: pd.DataFrame, targets: pd.DataFrame, roi_cols: Sequence[str],
                       windows_s: Iterable[float] = (300., 1800.)) -> pd.DataFrame:
    """Exposure of each ROI before each target time.

    Parameters
    ----------
    segments : pd.DataFrame
        `roi_segments`.
    targets : pd.DataFrame
        `roi_cols`, `t_start` (datetime, e.g. the start of a presentation) and any other columns (kept).
    windows_s : Iterable[float]
        Recent windows in s, e.g. the last 5 and 30 minutes.

    Returns
    -------
    pd.DataFrame
        `targets` plus, per channel (uv, green: input units x s; laser: s), the dose before `t_start`
        (`prior_<c>_dose_<est|lo|hi>`) and in each window (`prior_<c>_dose_<w>s_<est|lo|hi>`), the time since the
        ROI was last reached (`t_since_led_s`, `t_since_laser_s`; by estimate > 0, NaN: never), and the fraction of
        the LED dose estimate with high confidence (`prior_led_dose_high_conf_frac`). Segments that overlap
        `t_start` count up to it; segments with an unaligned clock are not in the lower bounds.
    """
    windows = [float(w) for w in windows_s]
    cols = _prior_columns(windows)
    rows = []
    seg_groups = {}
    if len(segments):
        for k, g in segments.groupby(list(roi_cols), dropna=False, sort=False):
            seg_groups[k if isinstance(k, tuple) else (k,)] = g
    for t in targets.to_dict('records'):
        g = seg_groups.get(tuple(t[c] for c in roi_cols))
        rows.append({**t, **_prior_one(g, t['t_start'], windows)})
    out = pd.DataFrame(rows)
    for c in cols:
        if c not in out:
            out[c] = np.nan
    return out


def prior_roi_columns(windows_s: Iterable[float] = (300., 1800.)) -> list[str]:
    """Columns `prior_roi_exposure` adds for these windows."""
    return _prior_columns([float(w) for w in windows_s])


def _prior_columns(windows: Sequence[float]) -> list[str]:
    cols = []
    for c in CHANNELS:
        cols += [f'prior_{c}_dose_{b}' for b in ('est', 'lo', 'hi')]
        for w in windows:
            cols += [f'prior_{c}_dose_{w:g}s_{b}' for b in ('est', 'lo', 'hi')]
    return cols + ['t_since_led_s', 't_since_laser_s', 'prior_led_dose_high_conf_frac']


def _prior_one(g: pd.DataFrame | None, t_start, windows: Sequence[float]) -> dict:
    out = {c: 0. for c in _prior_columns(windows)}
    out.update(t_since_led_s=np.nan, t_since_laser_s=np.nan, prior_led_dose_high_conf_frac=np.nan)
    if g is None or not _notna(t_start):
        return out
    t = pd.Timestamp(t_start)
    starts = pd.to_datetime(g['t_start']).to_numpy()
    ends = starts + pd.to_timedelta(pd.to_numeric(g['dur_s']), unit='s').to_numpy()
    before = starts < np.datetime64(t)
    if not before.any():
        return out
    g, starts, ends = g[before], starts[before], ends[before]
    t64 = np.datetime64(t)
    end_clip = np.minimum(ends, t64)
    unaligned = (g['time_source'] == 'qdspy_unaligned').to_numpy()
    for wname, w in [(None, None)] + [(f'{w:g}s', w) for w in windows]:
        lo_t = starts if w is None else np.maximum(starts, t64 - np.timedelta64(int(w * 1e6), 'us'))
        dur = np.clip((end_clip - lo_t) / np.timedelta64(1, 's'), 0, None)
        for c in CHANNELS:
            for b in ('est', 'lo', 'hi'):
                lv = g[f'{c}_{b}'].to_numpy(float)
                if b == 'lo':
                    lv = np.where(unaligned, 0., lv)
                name = f'prior_{c}_dose_{b}' if wname is None else f'prior_{c}_dose_{wname}_{b}'
                out[name] = float(np.sum(lv * dur))
    full = np.clip((end_clip - starts) / np.timedelta64(1, 's'), 0, None)
    led = (g['event'] == 'led_stimulus').to_numpy()
    reached_led = led & ((g['uv_est'].to_numpy(float) > 0) | (g['green_est'].to_numpy(float) > 0))
    reached_laser = g['laser_est'].to_numpy(float) > 0
    for name, m in (('t_since_led_s', reached_led), ('t_since_laser_s', reached_laser)):
        if m.any():
            out[name] = max(0., float((t64 - end_clip[m].max()) / np.timedelta64(1, 's')))
    led_dose = (g['uv_est'].to_numpy(float) + g['green_est'].to_numpy(float)) * full
    if led_dose[led].sum() > 0:
        high = (g['confidence'] == 'high').to_numpy()
        out['prior_led_dose_high_conf_frac'] = float(led_dose[led & high].sum() / led_dose[led].sum())
    return out


def roi_timeline(segments: pd.DataFrame, as_: str = 'events', bin_s: float = 60.,
                 t0=None) -> pd.DataFrame:
    """Light levels of one ROI over time from its `roi_segments`.

    as_='events': a step function, one row per interval of constant levels (`t_start`, `t_end`, `t_start_rel_s`,
    `t_end_rel_s` and `<c>_<est|lo|hi>` for c in uv, green, laser); levels between the intervals are 0.
    as_='binned': mean levels in bins of `bin_s` from `t0` (default: the first segment) to the end of the last one.
    Overlapping segments of one source (e.g. two stimuli whose clock alignment overlaps) count with their maximum.
    """
    cols = [f'{c}_{b}' for c in CHANNELS for b in ('est', 'lo', 'hi')]
    if len(segments) == 0:
        return pd.DataFrame(columns=['t_start', 't_end', 't_start_rel_s', 't_end_rel_s'] + cols)
    starts = pd.to_datetime(segments['t_start']).to_numpy()
    ends = starts + pd.to_timedelta(pd.to_numeric(segments['dur_s']), unit='s').to_numpy()
    t0 = np.datetime64(pd.Timestamp(t0)) if t0 is not None else starts.min()
    s = (starts - t0) / np.timedelta64(1, 's')
    e = (ends - t0) / np.timedelta64(1, 's')
    edges = np.unique(np.concatenate([s, e]))
    mids = (edges[:-1] + edges[1:]) / 2
    active = (s[None, :] <= mids[:, None]) & (e[None, :] > mids[:, None])  # (intervals, segments)
    levels = {c: np.where(active, segments[c].to_numpy(float)[None, :], 0.).max(axis=1) for c in cols}
    steps = pd.DataFrame({'t_start_rel_s': edges[:-1], 't_end_rel_s': edges[1:], **levels})
    steps = steps[active.any(axis=1)].reset_index(drop=True)
    if as_ == 'events':
        steps.insert(0, 't_start', t0 + (steps['t_start_rel_s'].to_numpy() * 1e6).astype('timedelta64[us]'))
        steps.insert(1, 't_end', t0 + (steps['t_end_rel_s'].to_numpy() * 1e6).astype('timedelta64[us]'))
        return steps
    if as_ != 'binned':
        raise ValueError(f"as_ must be 'events' or 'binned', got {as_}")
    n_bins = int(np.ceil(e.max() / bin_s)) if e.max() > 0 else 0
    b0 = np.arange(n_bins) * bin_s
    overlap = np.clip(np.minimum(b0[:, None] + bin_s, steps['t_end_rel_s'].to_numpy()[None, :])
                      - np.maximum(b0[:, None], steps['t_start_rel_s'].to_numpy()[None, :]), 0, None)
    binned = pd.DataFrame({'t_start_rel_s': b0, 't_end_rel_s': b0 + bin_s})
    for c in cols:
        binned[c] = overlap @ steps[c].to_numpy(float) / bin_s
    binned.insert(0, 't_start', t0 + (b0 * 1e6).astype('timedelta64[us]'))
    binned.insert(1, 't_end', t0 + ((b0 + bin_s) * 1e6).astype('timedelta64[us]'))
    return binned


def event_light_levels(events: pd.DataFrame, meta: Mapping | None = None,
                       levels: pd.DataFrame | None = None) -> pd.DataFrame:
    """Events with `mean_uv`, `mean_green` (level at the stimulus center, i.e. at the field it was centered on) and
    `extent_x_um`, `extent_y_um` (size of the lit area along XCoord, YCoord) filled for stimuli with known levels
    (`level_source` export, export_scaled, export_similar, none), and the column `level_source`. Default and unclear
    levels stay unknown (NaN, tag `light_levels`), as in `exposure_history.summarize_prior_exposure`."""
    meta = dict(meta or {})
    levels = load_light_levels() if levels is None else levels
    events = events.copy()
    all_maps, bin_um = load_light_maps()
    mats = screen_matrices(meta.get('stimulator_screen_x_axis'), meta.get('stimulator_screen_y_axis'))
    level_source = []
    for i, e in events.iterrows():
        if e['event'] != 'led_stimulus':
            level_source.append(None)
            continue
        match = match_stimulus(levels, e.get('stimulus'), e.get('stim_name'),
                               logged=str(e.get('time_source')).startswith('qdspy'))
        level_source.append(match['level_source'])
        if match['level_source'] in ('default', 'unclear'):
            continue
        cand = led_maps([all_maps[m] for m in match['maps']], meta.get('stimulator_color_map')) \
            if match['maps'] else []
        for led in ('uv', 'green'):
            events.at[i, f'mean_{led}'] = float(np.mean(
                [sample_map(c[led], bin_um, np.zeros(1), np.zeros(1), m)[0] for c in cand for m in mats])) \
                if cand else 0.
        ext = _extent(cand, bin_um, mats[0]) if cand else (0., 0.)
        events.at[i, 'extent_x_um'], events.at[i, 'extent_y_um'] = ext
        tags = [t for t in str(e.get('incomplete') or '').split(';') if t and t != 'light_levels']
        events.at[i, 'incomplete'] = ';'.join(tags)
    events['level_source'] = level_source
    return events


def _extent(cand: list[dict], bin_um: float, to_field: np.ndarray) -> tuple[float, float]:
    lit_maps = [(c['uv'] + c['green']) > 0.5 * (c['uv'] + c['green']).max() for c in cand
                if (c['uv'] + c['green']).max() > 0]  # bins at least half lit
    if not lit_maps:
        return 0., 0.
    lit = np.any(lit_maps, axis=0)
    rows, cols = np.nonzero(lit)
    ext_screen = np.array([(cols.max() - cols.min() + 1) * bin_um, (rows.max() - rows.min() + 1) * bin_um])
    ext_field = np.abs(to_field) @ ext_screen
    return float(ext_field[0]), float(ext_field[1])


def _notna(v) -> bool:
    if v is None:
        return False
    try:
        return not bool(pd.isna(v))
    except (TypeError, ValueError):
        return True


def _float(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f
