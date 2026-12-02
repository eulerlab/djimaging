import numpy as np
import pandas as pd
import pytest

from djimaging.utils import light_artifact as la


def synthetic_artifact(lat_s, fd=1 / 60.32, n_reps=3, line_dur=0.002, noise=0.02, seed=0, jumps_s=None):
    """Light artifact of chirp repetitions (only the steps matter): dark, ON at frame 120, OFF at frame 300 (trigger 2),
    then mid gray; rep length 1960 frames. The light is delayed by lat_s (+ jumps_s[rep]) relative to the triggers."""
    rng = np.random.default_rng(seed)
    rep_dur = 1960 * fd
    t0 = 1.0
    times = np.arange(0, t0 + n_reps * rep_dur + 1, line_dur)
    trace = np.zeros_like(times)
    triggers = []
    for r in range(n_reps):
        lat = lat_s + (jumps_s[r] if jumps_s is not None else 0.)
        t1 = t0 + r * rep_dur
        t2 = t1 + 300 * fd
        triggers += [t1, t2]
        trace[(times >= t1 + 120 * fd + lat) & (times < t2 + lat)] = 1.
        trace[(times >= t2 + 480 * fd + lat) & (times < t1 + 1780 * fd + lat)] = 0.5
    trace += noise * rng.standard_normal(times.size)
    return dict(trace=trace, times=times, triggertimes=np.array(triggers), line_dur=line_dur)


@pytest.mark.parametrize('lat_ms', [27., 65., 100.])
def test_chirp_step_latencies_recovers_delay(lat_ms):
    reps = la.chirp_step_latencies(synthetic_artifact(lat_ms / 1e3))
    assert len(reps) == 3
    np.testing.assert_allclose(reps.lat_off_ms, lat_ms, atol=2.)
    np.testing.assert_allclose(reps.lat_on_ms, lat_ms, atol=2.)
    np.testing.assert_allclose(reps.frame_ms, 1e3 / 60.32, atol=0.01)
    assert (reps.snr_off > 10).all()


def test_frame_jumps_are_visible_per_repetition():
    reps = la.chirp_step_latencies(synthetic_artifact(0.05, jumps_s=[0., 1 / 60., 0.]))
    assert reps.lat_off_ms.max() - reps.lat_off_ms.min() == pytest.approx(1e3 / 60., abs=2.)
    assert la.file_issue(3, 50., 50., reps.lat_off_ms.max() - reps.lat_off_ms.min()).startswith('jitter')


def test_incomplete_last_repetition_is_skipped():
    art = synthetic_artifact(0.05)
    cut = art['times'] < art['triggertimes'][-1] + 1.0  # last OFF step without the 2.6 s after it
    art = dict(art, times=art['times'][cut], trace=art['trace'][cut])
    assert len(la.chirp_step_latencies(art)) == 2


@pytest.mark.parametrize('args, expected', [
    ((5, 50., 50., 2.), None),
    ((5, 50., 50., 17.), 'jitter'),
    ((5, 66., 50., 2.), 'ON-OFF'),
    ((2, 50., 50., 2.), '2 repetitions'),
    ((5, 50., 50., 2., 'OSError: x'), 'error'),
])
def test_file_issue(args, expected):
    issue = la.file_issue(*args)
    assert issue is None if expected is None else issue.startswith(expected)


def test_measure_file_unreadable_file(tmp_path):
    res = la.measure_file(tmp_path / 'missing.smp')
    assert not res['reliable'] and res['issue'].startswith('error') and res['n_reps'] == 0


def test_raw_file_of(tmp_path):
    (tmp_path / 'Pre').mkdir()
    (tmp_path / 'Raw').mkdir()
    (tmp_path / 'Raw' / 'M1_LR_GCL0_Chirp.smp').touch()
    h5 = tmp_path / 'Pre' / 'SMP_M1_LR_GCL0_chirp.h5'
    assert la.raw_file_of(h5, 'Raw') == str(tmp_path / 'Raw' / 'M1_LR_GCL0_Chirp.smp')
    assert la.raw_file_of(tmp_path / 'Pre' / 'SMP_M1_LR_GCL1_chirp.h5', 'Raw') is None
    assert la.raw_file_of(h5, 'NoRaw') is None
    assert la.raw_file_of(tmp_path / 'Raw' / 'x.smp', 'Raw') == str(tmp_path / 'Raw' / 'x.smp')


def _files():
    rows = []
    for exp, (date, stim, table, lats, reliable) in enumerate([
            ('2020-01-01', 's1', 60., [64., 64.5], [True, True]),
            ('2020-01-02', 's1', 60., [65., 80.], [True, False]),
            ('2020-01-03', 's1', 60., [66.], [True]),
            ('2020-01-04', 's2', 0., [70., 72.], [False, False])]):
        for lat, rel in zip(lats, reliable):
            rows.append(dict(experimenter='A', date=pd.Timestamp(date).date(), exp_num=exp, stimulator_id=stim,
                             setupid=1, stimulator_delay_ms=table, lat_off_ms=lat, lat_on_ms=lat, reliable=rel))
    return pd.DataFrame(rows)


def test_experiment_delays_and_estimates():
    pk = ['experimenter', 'date', 'exp_num']
    df_exp = la.experiment_delays(_files(), pk)
    assert list(df_exp.n_reliable) == [2, 1, 1, 0]
    np.testing.assert_allclose(df_exp.lat_off_ms[:3], [64.25, 65., 66.])
    assert np.isnan(df_exp.lat_off_ms[3]) and df_exp.lat_off_all_ms[3] == 71.
    assert df_exp.diff_ms[1] == 5.

    est = la.stimulator_estimates(df_exp).set_index('stimulator_id')
    assert est.loc['s1', 'proposed_ms'] == 65. and est.loc['s1', 'ok'] and est.loc['s1', 'n_measured'] == 3
    assert est.loc['s1', 'diff_ms'] == 5. and est.loc['s1', 'n_reliable_files'] == 4
    assert not est.loc['s2', 'ok'] and np.isnan(est.loc['s2', 'proposed_ms'])
    assert est.loc['s2', 'measured_all_ms'] == 71.
