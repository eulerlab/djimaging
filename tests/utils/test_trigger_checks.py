import numpy as np
import pytest

from djimaging.utils.trigger_checks import check_triggers, check_triggers_of_presentations, trigger_timing


def _chirp_triggers(n_reps=5, period=33., t0=10., second=5.):
    """Two triggers per repetition (frame 0 and the OFF step)."""
    starts = t0 + np.arange(n_reps) * period
    return np.sort(np.concatenate([starts, starts + second]))


def test_good_repeated_triggers_have_no_issues():
    assert check_triggers(_chirp_triggers(), ntrigger_rep=2, isrepeated=True, duration=200.,
                          expected_timing=33.) == {}


def test_good_non_repeated_triggers_have_no_issues():
    t = 5. + np.arange(100) * 0.2
    assert check_triggers(t, ntrigger_rep=100, isrepeated=False, duration=30., expected_timing=0.2) == {}


def test_stimulus_without_triggers_is_not_checked():
    assert check_triggers(np.array([]), ntrigger_rep=0, isrepeated=False) == {}


def test_no_triggers():
    issues = check_triggers(np.array([]), ntrigger_rep=2, isrepeated=True)
    assert list(issues) == ['no_triggers']


def test_spurious_triggers_at_start_flat_channel():
    # A trigger channel without pulses gave two noise "triggers" at t=0 (Franke_Baden16 2014-09-01)
    issues = check_triggers(np.array([0., 0.]), ntrigger_rep=2, isrepeated=True, duration=195.,
                            expected_timing=33.)
    assert {'single_rep', 'duplicate'} <= set(issues)


def test_count_not_multiple():
    t = _chirp_triggers()[:-1]
    assert 'count' in check_triggers(t, ntrigger_rep=2, isrepeated=True)


def test_count_non_repeated():
    assert 'count' in check_triggers(np.arange(90) * 0.2, ntrigger_rep=100, isrepeated=False)


def test_count_stimulus_versions():
    # Blue/green flicker: 3 min (180 triggers) and 5 min (300 triggers) versions
    t = np.arange(180.)
    assert 'count' in check_triggers(t, ntrigger_rep=300, isrepeated=False)
    assert check_triggers(t, ntrigger_rep=300, isrepeated=False, ntrigger_versions=[180, 300],
                          expected_timing=1.) == {}
    issues = check_triggers(np.arange(200.), ntrigger_rep=300, isrepeated=False, ntrigger_versions=[180, 300])
    assert issues['count'] == '200 triggers, expected 180 or 300'


def test_count_rel_tol():
    # A few triggers missing at the end (recording stopped shortly before the stimulus end)
    t = np.arange(1488) * 0.2
    assert 'count' in check_triggers(t, ntrigger_rep=1500, isrepeated=False)
    assert check_triggers(t, ntrigger_rep=1500, isrepeated=False, count_rel_tol=0.02) == {}
    # Much shorter, or too many triggers, are still reported
    assert 'count' in check_triggers(t[:1400], ntrigger_rep=1500, isrepeated=False, count_rel_tol=0.02)
    assert 'count' in check_triggers(np.arange(1501) * 0.2, ntrigger_rep=1500, isrepeated=False, count_rel_tol=0.02)


def test_non_repeated_timing_is_the_trigger_interval():
    # A shortened recording has the typical interval; another trigger rate does not
    assert 'timing_vs_stimulus' not in check_triggers(np.arange(266) * 0.2, ntrigger_rep=1500, isrepeated=False,
                                                      expected_timing=0.2)
    assert 'timing_vs_stimulus' in check_triggers(np.arange(1500) * 0.25, ntrigger_rep=1500, isrepeated=False,
                                                  expected_timing=0.2)


def test_check_triggers_of_presentations_versions():
    rows = [dict(field=f, stim_name='blue', triggertimes=np.arange(n, dtype=float), ntrigger_rep=300,
                 isrepeated=False, ntrigger_versions=[180, 300]) for f, n in [('a', 300), ('b', 300), ('c', 180)]]
    assert len(check_triggers_of_presentations(rows, key_names=['field'])) == 0


def test_single_rep():
    issues = check_triggers(_chirp_triggers(n_reps=1), ntrigger_rep=2, isrepeated=True)
    assert list(issues) == ['single_rep']


def test_duplicate_trigger():
    t = np.sort(np.append(_chirp_triggers(), 10.05))
    issues = check_triggers(t, ntrigger_rep=2, isrepeated=True)
    assert 'duplicate' in issues
    assert 'count' in issues


def test_outside_recording():
    issues = check_triggers(_chirp_triggers(), ntrigger_rep=2, isrepeated=True, duration=100.)
    assert list(issues) == ['outside_recording']


def test_stimulator_delay_is_within_edge_tolerance():
    t = np.array([0.1, 5.1, 38.1, 43.1])
    assert check_triggers(t, ntrigger_rep=2, isrepeated=True, duration=43.) == {}


def test_missing_trigger_pair_gives_irregular_reps():
    t = _chirp_triggers(n_reps=6)
    t = np.delete(t, [4, 5])  # third repetition missing: period 66 s once
    issues = check_triggers(t, ntrigger_rep=2, isrepeated=True)
    assert 'irregular_reps' in issues


def test_shifted_pairing_gives_irregular_within_rep():
    # One missed trigger mixes up the pairing: count is a multiple of 2, but the pattern changes
    t = _chirp_triggers(n_reps=6)
    t = np.delete(t, [3, 8])
    issues = check_triggers(t, ntrigger_rep=2, isrepeated=True)
    assert 'irregular_within_rep' in issues
    assert 'count' not in issues


def test_timing_vs_stimulus():
    issues = check_triggers(_chirp_triggers(period=20.), ntrigger_rep=2, isrepeated=True, expected_timing=33.)
    assert list(issues) == ['timing_vs_stimulus']
    # The old chirp (32.49 s instead of 33 s) is within the tolerance
    assert check_triggers(_chirp_triggers(period=32.49), ntrigger_rep=2, isrepeated=True, expected_timing=33.) == {}


@pytest.mark.parametrize('t, ntrigger_rep, isrepeated, expected', [
    (_chirp_triggers(), 2, True, 33.),
    (_chirp_triggers(n_reps=1), 2, True, np.nan),
    (np.arange(10.), 10, False, 1.),
    (np.array([1.]), 1, False, np.nan),
])
def test_trigger_timing(t, ntrigger_rep, isrepeated, expected):
    assert trigger_timing(t, ntrigger_rep, isrepeated) == pytest.approx(expected, nan_ok=True)


def _row(field, t, stim_name='chirp', nframes=1600, scan_period=0.128):
    return dict(field=field, stim_name=stim_name, triggertimes=t, ntrigger_rep=2, isrepeated=True,
                nframes=nframes, scan_period=scan_period)


def test_check_triggers_of_presentations():
    rows = [_row('GCL0', _chirp_triggers()), _row('GCL1', _chirp_triggers(t0=12.)),
            _row('GCL2', np.array([0., 0.])), _row('GCL3', _chirp_triggers(period=25.))]
    df = check_triggers_of_presentations(rows, key_names=['field', 'stim_name'])
    assert list(df['field']) == ['GCL2', 'GCL3']
    assert 'duplicate' in df['issues'].iloc[0]
    assert df['issues'].iloc[1] == 'timing_vs_stimulus'
    assert df['n_triggers'].tolist() == [2, 10]

    df_all = check_triggers_of_presentations(rows, key_names=['field', 'stim_name'], only_broken=False)
    assert len(df_all) == 4
    assert list(df_all.columns) == ['field', 'stim_name', 'n_triggers', 'issues', 'details']


def test_check_triggers_of_presentations_reference_rows():
    rows = [_row('GCL3', _chirp_triggers(period=25.))]
    # Alone it defines the typical timing itself
    assert len(check_triggers_of_presentations(rows, key_names=['field'])) == 0
    reference = [_row('GCL0', _chirp_triggers()), _row('GCL1', _chirp_triggers()), *rows]
    df = check_triggers_of_presentations(rows, key_names=['field'], reference_rows=reference)
    assert df['issues'].tolist() == ['timing_vs_stimulus']


def test_check_triggers_of_presentations_empty():
    df = check_triggers_of_presentations([], key_names=['field'])
    assert len(df) == 0
    assert list(df.columns) == ['field', 'n_triggers', 'issues', 'details']
