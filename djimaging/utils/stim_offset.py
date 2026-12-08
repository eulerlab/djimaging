"""
Offset of the stimulus center from the scan field center, estimated from RF positions (logging only).

If the RFs sit on their ROIs on average, the mean of (RF center - ROI position) over many ROIs is the error of the
assumed stimulus center: RF positions are computed with the stimulus center at the field center plus the stimulator
offset (`Stimulator.offset_relx_um`, `offset_rely_um`), so `proposed = table offset - mean(RF - ROI)` would make that
mean zero. Single ROIs are noisy (RF fits, real soma-RF offsets); only means over many ROIs and fields are meaningful.
All positions are in the field frame (XCoord, YCoord) in um.

Two independent RF estimates:
- Noise: RF centers of the dense noise (`RfRoiOffset`, Gaussian fit of the sRF).
- Moving bar: per ROI, the response timing over the bar directions. The bar crosses the stimulus center at the same
  time in every direction and reaches an RF at `p` `p . u(d) / v` later (`u(d)`: direction of motion in the field
  frame, `v`: speed). The responses per direction are aligned to a shared template by cross-correlation, and the lags
  are fitted with `lag(d) = t0 + p . u(d) / v`, weighted by the response amplitude. Latency, ON vs OFF edge and bar
  width are the same for all directions and go into `t0`. Precision: the same fit per repetition (`rep_sd_um`).
  Method from eyewire2-functional-analysis (scripts/analysis/rf_offsets), where the bar centers followed the ROI
  positions within a field with slope ~1.1 and agreed with mouse-cam RF centers per ROI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------------------------------------------------
# Moving bar RF centers
# ----------------------------------------------------------------------------------------------------------------------
def bar_traces(snippets: np.ndarray, snippets_t0: np.ndarray, trigger_times: np.ndarray, dt: float,
               fs: float = 0.01, n_base: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Snippets resampled to a common time axis relative to the trigger of each trial, baseline-subtracted.

    Parameters
    ----------
    snippets : (time, trials)
    snippets_t0 : (trials,) start time of each snippet
    trigger_times : (trials,) trigger time of each trial
    dt : sampling interval of the snippets (s)
    fs : sampling interval of the output (s)
    n_base : the median of the first `n_base` output samples is subtracted

    Returns
    -------
    traces : (trials, time)
    grid : (time,) time relative to the trigger (s)
    """
    from scipy.interpolate import CubicSpline
    snippets = np.asarray(snippets, dtype=float)
    t_rel = np.asarray(snippets_t0, dtype=float) - np.asarray(trigger_times, dtype=float)
    n_t, n_trials = snippets.shape
    t_start, t_end = np.max(t_rel), np.min(t_rel) + (n_t - 1) * dt
    grid = np.arange(t_start, t_end, fs)
    traces = np.stack([CubicSpline(np.arange(n_t) * dt + t_rel[k], snippets[:, k])(grid) for k in range(n_trials)])
    return traces - np.median(traces[:, :n_base], axis=1, keepdims=True), grid


def bar_center(traces: np.ndarray, trial_dirs_deg: np.ndarray, speed_um_s: float, fs: float,
               max_lag_s: float = 0.7, n_iter: int = 4) -> np.ndarray:
    """RF center (um) relative to the stimulus center from the bar response timing.

    Parameters
    ----------
    traces : (trials, time), see `bar_traces`
    trial_dirs_deg : (trials,) direction of motion of each trial in the frame of the result
        (e.g. the field frame: 0 = +XCoord, 90 = +YCoord)
    speed_um_s : bar speed
    fs : sampling interval of `traces` (s)

    Returns
    -------
    (2,) position along the 0 and 90 degree axes; NaN if there is no response.
    """
    trial_dirs_deg = np.asarray(trial_dirs_deg, dtype=float)
    dirs = np.unique(trial_dirs_deg)
    if len(dirs) < 3:
        raise ValueError(f"Need at least 3 directions, got {dirs}")
    x = np.stack([traces[trial_dirs_deg == d].mean(axis=0) for d in dirs])
    amp = x.max(axis=1) - x.min(axis=1)
    if not np.all(np.isfinite(amp)) or amp.max() <= 0:
        return np.full(2, np.nan)
    w = amp / amp.max()
    n_lag = int(round(max_lag_s / fs))
    lag_range = np.arange(-n_lag, n_lag + 1)
    shifted = np.stack([np.roll(x, -lag, axis=1) for lag in lag_range])  # (lags, dirs, time)
    lags = np.zeros(len(dirs), int)
    for _ in range(n_iter):
        template = np.mean([np.roll(x[i], -lags[i]) * w[i] for i in range(len(dirs))], axis=0)
        lags = lag_range[np.argmax(shifted @ template, axis=0)]
        lags -= int(np.round(np.average(lags, weights=w)))
    u = np.stack([np.cos(np.deg2rad(dirs)), np.sin(np.deg2rad(dirs))], axis=1)
    a = np.column_stack([np.ones(len(dirs)), u / speed_um_s]) * np.sqrt(w)[:, None]
    beta, *_ = np.linalg.lstsq(a, lags * fs * np.sqrt(w), rcond=None)
    return beta[1:]


def mb_rf_center(snippets: np.ndarray, snippets_t0: np.ndarray, trigger_times: np.ndarray, dt: float,
                 dirs_deg: np.ndarray, speed_um_s: float, fs: float = 0.01, max_lag_s: float = 0.7) -> dict:
    """Moving bar RF center of one ROI, from all trials and per repetition.

    `dirs_deg` are the directions of the trials of one repetition (in `trial_info` order, e.g. `field_dirs_deg` of
    MbDirectionMap); the snippets contain whole repetitions in that order.

    Returns
    -------
    dict with `relx_um`, `rely_um` (relative to the stimulus center, all trials), `rep_sd_um` (RMS over both axes of
    the SD of the per-repetition estimates; NaN for one repetition) and `n_reps`.
    """
    snippets = np.asarray(snippets, dtype=float)
    dirs_deg = np.asarray(dirs_deg, dtype=float)
    n_trials, n_dirs = snippets.shape[1], len(dirs_deg)
    if n_trials % n_dirs != 0:
        raise ValueError(f"{n_trials} snippets are not a multiple of {n_dirs} directions")
    n_reps = n_trials // n_dirs
    trial_dirs = np.tile(dirs_deg, n_reps)
    traces, _ = bar_traces(snippets, snippets_t0, trigger_times, dt, fs=fs)
    p = bar_center(traces, trial_dirs, speed_um_s, fs, max_lag_s=max_lag_s)
    if n_reps >= 2:
        reps = np.array([bar_center(traces[i * n_dirs:(i + 1) * n_dirs], dirs_deg, speed_um_s, fs,
                                    max_lag_s=max_lag_s) for i in range(n_reps)])
        rep_sd = float(np.sqrt(np.mean(np.var(reps, axis=0, ddof=1))))
    else:
        rep_sd = np.nan
    return dict(relx_um=float(p[0]), rely_um=float(p[1]), rep_sd_um=rep_sd, n_reps=n_reps)


# ----------------------------------------------------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------------------------------------------------
def summarize_offsets(dx: np.ndarray, dy: np.ndarray) -> dict:
    """Mean, SEM and median of RF - ROI offsets of one presentation (NaN-free input)."""
    dx, dy = np.asarray(dx, dtype=float), np.asarray(dy, dtype=float)
    n = len(dx)

    def sem(v):
        return float(np.std(v, ddof=1) / np.sqrt(n)) if n > 1 else None

    return dict(
        n_rois=n,
        rf_roi_relx_um=float(np.mean(dx)) if n else None, rf_roi_rely_um=float(np.mean(dy)) if n else None,
        sem_relx_um=sem(dx), sem_rely_um=sem(dy),
        median_relx_um=float(np.median(dx)) if n else None, median_rely_um=float(np.median(dy)) if n else None)


def stimulator_offset_estimates(df_fields: pd.DataFrame, min_fields: int = 10, z_min: float = 3.) -> pd.DataFrame:
    """One row per stimulator from per-presentation means (columns of `summarize_offsets` plus stimulator_id,
    setupid, date, offset_relx_um, offset_rely_um of the Stimulator row).

    The mean and SEM are taken over presentations (fields), not ROIs, because the stimulus centering varies between
    fields. `proposed_relx_um` / `proposed_rely_um`: the Stimulator offset that would make the mean RF - ROI offset
    zero.
    `ok`: at least `min_fields` presentations and the mean is more than `z_min` SEM from zero on at least one axis,
    i.e. a correction would be supported by the data. Only for logging; nothing is corrected.
    """
    cols = ['stimulator_id', 'setupid', 'n_fields', 'n_rois', 'first_date', 'last_date', 'table_relx_um',
            'table_rely_um', 'rf_roi_relx_um', 'sem_relx_um', 'rf_roi_rely_um', 'sem_rely_um', 'proposed_relx_um',
            'proposed_rely_um', 'ok']
    df = df_fields[df_fields['n_rois'] > 0].dropna(subset=['rf_roi_relx_um', 'rf_roi_rely_um'])
    rows = []
    for stimulator_id, d in df.groupby('stimulator_id'):
        n = len(d)
        mx, my = d['rf_roi_relx_um'].mean(), d['rf_roi_rely_um'].mean()
        sx = d['rf_roi_relx_um'].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        sy = d['rf_roi_rely_um'].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        tx, ty = float(d['offset_relx_um'].iloc[0]), float(d['offset_rely_um'].iloc[0])
        z = np.nanmax([abs(mx) / sx if sx > 0 else np.nan, abs(my) / sy if sy > 0 else np.nan])
        rows.append(dict(
            stimulator_id=stimulator_id, setupid=d['setupid'].iloc[0], n_fields=n, n_rois=int(d['n_rois'].sum()),
            first_date=d['date'].min(), last_date=d['date'].max(), table_relx_um=tx, table_rely_um=ty,
            rf_roi_relx_um=mx, sem_relx_um=sx, rf_roi_rely_um=my, sem_rely_um=sy,
            proposed_relx_um=tx - mx, proposed_rely_um=ty - my,
            ok=bool(n >= min_fields and np.isfinite(z) and z > z_min)))
    return pd.DataFrame(rows, columns=cols)
