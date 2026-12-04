"""Detect broken trigger times of a stimulus presentation.

Checks use only the trigger times, the expected number of triggers of the stimulus (``ntrigger_rep``,
``isrepeated``, and for non-repeated stimuli with versions of different length
``stim_dict['ntrigger_versions']``) and optionally the recording duration and the typical trigger timing of the stimulus (from the other
presentations of the same stimulus). They do not read raw data.

Issue codes (see :func:`check_triggers`):

- ``no_triggers``: no triggers, although the stimulus has triggers (e.g. a flat trigger channel).
- ``count``: number of triggers is not a multiple of ``ntrigger_rep`` (repeated) or not one of the accepted counts
  ``ntrigger_versions`` (default ``[ntrigger_rep]``; not repeated). With ``count_rel_tol`` a non-repeated
  presentation may have up to that fraction of triggers fewer (recording stopped shortly before the stimulus end).
- ``single_rep``: a repeated stimulus with fewer than two complete repetitions.
- ``duplicate``: two triggers closer than ``min_interval`` (spurious triggers, e.g. from noise).
- ``outside_recording``: triggers before the start or after the end of the recording.
- ``irregular_reps``: repetitions of unequal length (missing or extra triggers within the presentation).
- ``irregular_within_rep``: the trigger pattern within a repetition differs between repetitions.
- ``timing_vs_stimulus``: repetition period (repeated) or median trigger interval (not repeated) differs from the
  typical one of the stimulus (e.g. wrong stimulus or wrongly listed file). For non-repeated stimuli the interval is
  used, not the span, so that versions of different length and shortened recordings share one typical value.
"""
from __future__ import annotations

import numpy as np

ISSUE_CODES = ('no_triggers', 'count', 'single_rep', 'duplicate', 'outside_recording', 'irregular_reps',
               'irregular_within_rep', 'timing_vs_stimulus')


def trigger_timing(triggertimes: np.ndarray, ntrigger_rep: int, isrepeated: bool) -> float:
    """Characteristic duration of the triggers: median repetition period (repeated) or median trigger interval
    (not repeated).

    Returns NaN if it cannot be computed (fewer than two complete repetitions, or fewer than two triggers).
    """
    triggertimes = np.asarray(triggertimes, dtype=float).ravel()
    if ntrigger_rep <= 0 or triggertimes.size < 2:
        return np.nan
    if isrepeated:
        rep_starts = triggertimes[::ntrigger_rep]
        if triggertimes.size // ntrigger_rep < 2:
            return np.nan
        return float(np.median(np.diff(rep_starts[:triggertimes.size // ntrigger_rep])))
    return float(np.median(np.diff(triggertimes)))


def check_triggers(triggertimes: np.ndarray, ntrigger_rep: int, isrepeated: bool, duration: float | None = None,
                   expected_timing: float | None = None, ntrigger_versions=None, count_rel_tol: float = 0.,
                   min_interval: float = 0.1, abs_tol: float = 0.25, rel_tol: float = 0.05, stim_rel_tol: float = 0.1,
                   edge_tol: float = 0.5) -> dict[str, str]:
    """Check the trigger times of one presentation.

    Parameters
    ----------
    triggertimes : array
        Trigger times in seconds (on the recording time axis, incl. the stimulator delay).
    ntrigger_rep : int
        Number of triggers (per repetition, if repeated) of the stimulus. Stimuli without triggers (``<= 0``) are
        not checked.
    isrepeated : bool
        Whether the stimulus is repeated.
    duration : float, optional
        Recording duration in seconds (``nframes * scan_period``). Enables ``outside_recording``.
    expected_timing : float, optional
        Typical :func:`trigger_timing` of the stimulus (e.g. the median over its presentations). Enables
        ``timing_vs_stimulus``.
    ntrigger_versions : list of int, optional
        Accepted trigger counts of a non-repeated stimulus with versions of different length
        (``stim_dict['ntrigger_versions']``). Default: ``[ntrigger_rep]``. Ignored for repeated stimuli.
    count_rel_tol : float
        Non-repeated stimuli: a count from ``(1 - count_rel_tol) * version`` up to ``version`` is accepted (a few
        triggers missing at the end). Default 0: exact.
    min_interval : float
        Minimum interval between two triggers in seconds.
    abs_tol, rel_tol : float
        Tolerance for irregular repetitions: ``max(abs_tol, rel_tol * value)``.
    stim_rel_tol : float
        Relative tolerance of ``timing_vs_stimulus``.
    edge_tol : float
        Tolerance in seconds of ``outside_recording`` (covers the stimulator delay).

    Returns
    -------
    dict
        Issue code -> description; empty if no issue was found.
    """
    issues = {}
    if ntrigger_rep is None or ntrigger_rep <= 0:
        return issues
    t = np.asarray(triggertimes, dtype=float).ravel()
    n = t.size

    if n == 0:
        issues['no_triggers'] = f'no triggers, expected {ntrigger_rep}{" per repetition" if isrepeated else ""}'
        return issues

    n_reps = n // ntrigger_rep
    if isrepeated:
        if n % ntrigger_rep != 0:
            issues['count'] = f'{n} triggers, not a multiple of {ntrigger_rep}'
        if n_reps < 2:
            issues['single_rep'] = f'{n_reps} complete repetitions'
    else:
        versions = sorted({int(v) for v in ntrigger_versions}) if ntrigger_versions else [int(ntrigger_rep)]
        if not any((1 - count_rel_tol) * v <= n <= v for v in versions):
            issues['count'] = f'{n} triggers, expected {" or ".join(map(str, versions))}'

    if n > 1:
        intervals = np.diff(t)
        n_short = int(np.sum(intervals < min_interval))
        if n_short > 0:
            issues['duplicate'] = f'{n_short} trigger intervals < {min_interval} s (min {intervals.min():.3g} s)'

    if duration is not None and np.isfinite(duration):
        if t.min() < -edge_tol or t.max() > duration + edge_tol:
            issues['outside_recording'] = (f'triggers {t.min():.2f} to {t.max():.2f} s, '
                                           f'recording 0 to {duration:.2f} s')

    if isrepeated and n_reps >= 2:
        reps = t[:n_reps * ntrigger_rep].reshape(n_reps, ntrigger_rep)

        if n_reps >= 3:
            periods = np.diff(reps[:, 0])
            med = np.median(periods)
            bad = np.abs(periods - med) > max(abs_tol, rel_tol * abs(med))
            if np.any(bad):
                issues['irregular_reps'] = (f'{int(bad.sum())} of {periods.size} repetition periods differ from '
                                            f'the median {med:.2f} s (range {periods.min():.2f} to {periods.max():.2f} s)')

        if ntrigger_rep >= 2:
            pattern = reps - reps[:, :1]
            med_pattern = np.median(pattern, axis=0)
            dev = np.abs(pattern - med_pattern)
            bad = np.any(dev > np.maximum(abs_tol, rel_tol * np.abs(med_pattern)), axis=1)
            if np.any(bad) and n_reps >= 3:
                issues['irregular_within_rep'] = (f'{int(bad.sum())} of {n_reps} repetitions have another trigger '
                                                  f'pattern (max deviation {dev.max():.2f} s)')

    if expected_timing is not None and np.isfinite(expected_timing) and expected_timing > 0:
        timing = trigger_timing(t, ntrigger_rep, isrepeated)
        if np.isfinite(timing) and abs(timing - expected_timing) > stim_rel_tol * expected_timing:
            what = 'repetition period' if isrepeated else 'trigger interval'
            issues['timing_vs_stimulus'] = f'{what} {timing:.2f} s, typical for the stimulus {expected_timing:.2f} s'

    return issues


def check_triggers_of_presentations(rows: list[dict], key_names: list[str], only_broken: bool = True,
                                    reference_rows: list[dict] | None = None, **check_kwargs):
    """Check the triggers of many presentations; the typical timing of a stimulus is the median over its
    presentations (``reference_rows``, default ``rows``).

    Parameters
    ----------
    rows : list of dict
        One dict per presentation with the primary key (``key_names``, incl. ``stim_name``) and ``triggertimes``,
        ``ntrigger_rep``, ``isrepeated`` and optionally ``ntrigger_versions``, ``nframes`` and ``scan_period`` (for the
        recording duration).
    key_names : list of str
        Primary key attributes to report.
    only_broken : bool
        Return only presentations with at least one issue.
    reference_rows : list of dict, optional
        Presentations (``stim_name``, ``triggertimes``, ``ntrigger_rep``, ``isrepeated``) defining the typical timing
        of each stimulus. Default: ``rows``.
    **check_kwargs
        Passed to :func:`check_triggers`.

    Returns
    -------
    pandas.DataFrame
        One row per presentation: the key, ``n_triggers``, ``issues`` (comma-separated codes) and ``details``.
    """
    import pandas as pd

    timings = {}
    for row in (rows if reference_rows is None else reference_rows):
        timings.setdefault(row['stim_name'], []).append(
            trigger_timing(row['triggertimes'], row['ntrigger_rep'], row['isrepeated']))
    expected = {stim: (float(np.nanmedian(v)) if np.any(np.isfinite(v)) else np.nan) for stim, v in timings.items()}

    records = []
    for row in rows:
        nframes, scan_period = row.get('nframes'), row.get('scan_period')
        duration = nframes * scan_period if nframes is not None and scan_period is not None and scan_period > 0 \
            else None
        issues = check_triggers(row['triggertimes'], row['ntrigger_rep'], row['isrepeated'], duration=duration,
                                expected_timing=expected.get(row['stim_name']),
                                ntrigger_versions=row.get('ntrigger_versions'), **check_kwargs)
        if only_broken and not issues:
            continue
        records.append({**{k: row[k] for k in key_names},
                        'n_triggers': int(np.asarray(row['triggertimes']).size),
                        'issues': ', '.join(issues),
                        'details': '; '.join(f'{code}: {msg}' for code, msg in issues.items())})
    return pd.DataFrame(records, columns=[*key_names, 'n_triggers', 'issues', 'details'])
