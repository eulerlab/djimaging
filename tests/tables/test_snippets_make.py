"""Tests for SnippetsTemplate / GroupSnippetsTemplate table methods (key_source, make, plot1) with fake relations.

The cutting helpers are tested in tests/utils/test_snippet_utils.py; here we test what ``make`` does with them:
which trace samples, times and triggers end up in the inserted row, the trigger delay, the dropped last repetition,
the per-repetition baseline and the dtypes. Most tests use a ramp trace (``pp_trace[i] == i``), so snippet values
identify the trace indices they were cut from.
"""
import matplotlib

matplotlib.use('Agg')

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

from djimaging.tables.core import snippets as snippets_module  # noqa: E402
from djimaging.tables.core.snippets import GroupSnippetsTemplate, SnippetsTemplate  # noqa: E402
from tests.tables._fake_dj import FakeRel, make_fake  # noqa: E402

KEY = dict(experimenter='x', date='2026-01-01', exp_num=1, field='f1', stim_name='chirp', roi_id=3)


def _snippets_table(n=60, dt=0.1, t0=0., triggertimes=(0., 1., 2., 3., 4., 5.), ntrigger_rep=2, stim_dict=None,
                    snippet_base_dt=None, pad_trace=False, pp_trace=None):
    pp_trace = np.arange(n, dtype=float) if pp_trace is None else pp_trace
    stimulus = FakeRel(dict(stim_name='chirp', stim_dict=stim_dict, ntrigger_rep=ntrigger_rep,
                            snippet_base_dt=snippet_base_dt))
    return make_fake(
        SnippetsTemplate, ['make', 'get_snippet_base_dt', 'key_source'],
        stimulus_table=stimulus,
        presentation_table=FakeRel(dict(triggertimes=np.asarray(triggertimes, dtype=float))),
        preprocesstraces_table=FakeRel(dict(pp_trace_t0=t0, pp_trace_dt=dt, pp_trace=pp_trace)),
        _pad_trace=pad_trace)


def _make(**kwargs):
    table = _snippets_table(**kwargs)
    table.make(dict(KEY))
    assert len(table.inserted) == 1
    return table.inserted[0]


# ---------------------------------------------------------------------------
# SnippetsTemplate.make
# ---------------------------------------------------------------------------

def test_make_cuts_one_snippet_per_repetition():
    # 6 triggers, 2 per repetition -> 3 repetitions of 2 s (20 samples); the trace covers all of them exactly
    row = _make()
    assert {k: row[k] for k in KEY} == KEY
    assert row['snippets'].shape == (20, 3)
    np.testing.assert_array_equal(row['snippets'], np.arange(60).reshape(3, 20).T)
    np.testing.assert_allclose(row['snippets_t0'], [0., 2., 4.])
    np.testing.assert_array_equal(row['triggertimes_snippets'], [[0., 2., 4.], [1., 3., 5.]])
    assert row['snippets_dt'] == 0.1
    assert row['droppedlastrep_flag'] == 0


def test_make_dtypes():
    row = _make(pp_trace=np.arange(60, dtype=np.int16))
    assert row['snippets'].dtype == np.float32
    assert row['triggertimes_snippets'].dtype == np.float32
    assert row['snippets_t0'].dtype == np.float64
    assert type(row['droppedlastrep_flag']) is int
    np.testing.assert_array_equal(row['snippets'][:, 1], np.arange(20, 40))


def test_make_snippet_times_match_trace_times_with_offset_and_odd_dt():
    # Trace starts at t0=10.3 s with dt=0.128 s (non-integer samples per repetition); triggers between samples
    dt, t0, n = 0.128, 10.3, 200
    trace_times = t0 + np.arange(n) * dt
    triggertimes = t0 + np.array([0.05, 6.45, 12.83])
    row = _make(n=n, dt=dt, t0=t0, triggertimes=triggertimes, ntrigger_rep=1)

    n_frames, n_reps = row['snippets'].shape
    assert n_reps == 3
    assert n_frames == 50  # median spacing of the closest samples
    snippets_times = row['snippets_t0'][None, :] + np.arange(n_frames)[:, None] * row['snippets_dt']
    # Each snippet is the trace segment starting at the sample closest to its trigger
    for rep in range(n_reps):
        i0 = int(np.argmin(np.abs(trace_times - triggertimes[rep])))
        np.testing.assert_array_equal(row['snippets'][:, rep], np.arange(i0, i0 + n_frames))
        np.testing.assert_allclose(snippets_times[:, rep], trace_times[i0:i0 + n_frames])
    assert np.all(np.abs(row['snippets_t0'] - triggertimes) <= dt / 2)
    np.testing.assert_allclose(row['triggertimes_snippets'][0], triggertimes, rtol=1e-6)


@pytest.mark.parametrize('delay', [0.5, -0.3])
def test_make_trigger_delay_shifts_the_window_not_the_triggers(delay):
    # The light reaches the retina `delay` after the trigger: the snippets start at trigger + delay
    triggertimes = np.array([1., 3., 5.])
    row = _make(n=80, triggertimes=triggertimes, ntrigger_rep=1, stim_dict=dict(trigger_delay=delay))
    np.testing.assert_allclose(row['snippets_t0'], triggertimes + delay)
    np.testing.assert_array_equal(row['snippets'][0], np.round((triggertimes + delay) / 0.1))
    np.testing.assert_array_equal(row['triggertimes_snippets'], [triggertimes])


@pytest.mark.parametrize('stim_dict', [None, dict(), dict(other=1)])
def test_make_without_trigger_delay_uses_zero(stim_dict):
    row = _make(stim_dict=stim_dict)
    np.testing.assert_allclose(row['snippets_t0'], [0., 2., 4.])


def test_make_drops_incomplete_last_repetition():
    # The trace ends 1 s into the third repetition
    row = _make(n=50)
    assert row['snippets'].shape == (20, 2)
    np.testing.assert_array_equal(row['triggertimes_snippets'], [[0., 2.], [1., 3.]])
    assert row['droppedlastrep_flag'] == 1


def test_make_drops_last_repetition_with_missing_triggers():
    # The trace is long enough, but the last repetition has only 1 of 2 triggers (stimulus cancelled)
    row = _make(n=100, triggertimes=(0., 1., 2., 3., 4.))
    assert row['snippets'].shape == (20, 2)
    assert row['triggertimes_snippets'].shape == (2, 2)
    assert row['droppedlastrep_flag'] == 1


def test_make_keeps_last_repetition_with_extra_samples():
    row = _make(n=75)
    assert row['snippets'].shape == (20, 3)
    assert row['droppedlastrep_flag'] == 0


def test_make_single_repetition_uses_rest_of_trace():
    row = _make(n=30, triggertimes=(0.5, 1.5), ntrigger_rep=2)
    np.testing.assert_array_equal(row['snippets'], np.arange(5, 30)[:, None])
    np.testing.assert_allclose(row['snippets_t0'], [0.5])
    np.testing.assert_array_equal(row['triggertimes_snippets'], [[0.5], [1.5]])
    assert row['droppedlastrep_flag'] == 0


def test_make_pad_trace_snippets_include_first_sample_of_next_repetition():
    row = _make(n=61, pad_trace=True, triggertimes=(0.05, 1., 2.05, 3., 4.05, 5.))
    assert row['snippets'].shape == (21, 3)
    # pad_trace starts at the sample at/before the trigger and adds one sample, so every trigger of a repetition
    # and the start of the next one lie inside the snippet times
    np.testing.assert_array_equal(row['snippets'][0], [0, 20, 40])
    assert row['snippets'][-1, 0] == row['snippets'][0, 1]
    np.testing.assert_allclose(row['snippets_t0'], [0., 2., 4.])
    assert row['droppedlastrep_flag'] == 0


@pytest.mark.xfail(strict=True, reason="BUG?: with _pad_trace=True a complete last repetition is dropped when the "
                                       "trace ends exactly at its end (only the padding sample is missing)")
def test_make_pad_trace_keeps_complete_last_repetition():
    # Same trace as without padding (test_make_cuts_one_snippet_per_repetition): all 3 repetitions are complete
    row = _make(n=60, pad_trace=True)
    assert row['snippets'].shape[1] == 3
    assert row['droppedlastrep_flag'] == 0
    np.testing.assert_array_equal(row['snippets'][:20, 2], np.arange(40, 60))


def test_make_matches_cellviz_trial_cutting():
    """CellViz's trial panel must cut repeats exactly like Snippets.make (CLAUDE.md)."""
    from djimaging.cellviz.data import StimulusInfo, Trace
    from djimaging.cellviz.trials import roi_snippets

    rng = np.random.default_rng(1)
    dt, t0, n = 0.128, 2.1, 300
    pp_trace = rng.normal(size=n)
    triggertimes = t0 + np.array([0.3, 3.5, 6.7, 9.9, 13.1, 16.3, 19.5, 22.7])
    for pad_trace in [False, True]:
        for delay in [0., 0.2]:
            row = _make(n=n, dt=dt, t0=t0, pp_trace=pp_trace, triggertimes=triggertimes, ntrigger_rep=2,
                        stim_dict=dict(trigger_delay=delay), pad_trace=pad_trace)
            stim = StimulusInfo(isrepeated=True, ntrigger_rep=2, trigger_delay=delay, pad_trace=pad_trace)
            cv = roi_snippets(Trace(times=t0 + np.arange(n) * dt, values=pp_trace), triggertimes, stim)
            np.testing.assert_allclose(row['snippets'], cv.values, rtol=1e-6)
            rel_times = (row['snippets_t0'][None, :] + np.arange(row['snippets'].shape[0])[:, None] * dt
                         - row['triggertimes_snippets'][0][None, :])
            np.testing.assert_allclose(rel_times, cv.rel_times, atol=1e-5)


@pytest.mark.parametrize('err_triggers', [(), (20., 21.)])
def test_make_error_names_the_key(err_triggers):
    # No triggers at all, or triggers outside the trace (beyond atol)
    table = _snippets_table(triggertimes=err_triggers)
    with pytest.raises(ValueError, match="'roi_id': 3"):
        table.make(dict(KEY))
    assert table.inserted == []


# ---------------------------------------------------------------------------
# Baseline (Stimulus.snippet_base_dt)
# ---------------------------------------------------------------------------

def test_make_subtracts_per_repetition_median_baseline():
    rng = np.random.default_rng(0)
    signal = np.tile(np.r_[np.zeros(5), np.ones(15)], 3) + rng.normal(scale=0.01, size=60)
    offsets = np.repeat([1., -2., 5.], 20)
    row = _make(pp_trace=signal + offsets, snippet_base_dt=0.5)
    # 0.5 s / 0.1 s = 5 baseline samples per repetition: their median is subtracted per repetition
    expected = (signal + offsets).reshape(3, 20).T
    expected = expected - np.median(expected[:5], axis=0)
    np.testing.assert_allclose(row['snippets'], expected, rtol=1e-6, atol=1e-6)
    assert np.all(np.abs(np.median(row['snippets'][:5], axis=0)) < 1e-6)
    np.testing.assert_allclose(row['snippets'][10], 1., atol=0.05)


def test_make_baseline_rounds_to_samples():
    # 0.26 s / 0.1 s -> 3 samples (ramp: median of 0, 1, 2 is 1)
    row = _make(snippet_base_dt=0.26)
    np.testing.assert_allclose(row['snippets'][:, 0], np.arange(20) - 1.)


@pytest.mark.parametrize('snippet_base_dt', [None, np.nan])
def test_make_without_baseline_keeps_values(snippet_base_dt):
    row = _make(snippet_base_dt=snippet_base_dt)
    np.testing.assert_array_equal(row['snippets'], np.arange(60).reshape(3, 20).T)


def test_make_baseline_longer_than_snippet_uses_whole_snippet():
    row = _make(snippet_base_dt=10.)
    np.testing.assert_allclose(np.median(row['snippets'], axis=0), 0.)


@pytest.mark.xfail(strict=True, reason="BUG: a snippet_base_dt shorter than half a sample gives 0 baseline samples, "
                                       "the median of an empty slice is NaN and all snippets are stored as NaN")
@pytest.mark.parametrize('snippet_base_dt', [0., 0.04])
def test_make_baseline_shorter_than_half_a_sample_keeps_snippets_finite(snippet_base_dt):
    row = _make(snippet_base_dt=snippet_base_dt)
    assert np.all(np.isfinite(row['snippets']))


def test_get_snippet_base_dt():
    assert _snippets_table(snippet_base_dt=0.64).get_snippet_base_dt('chirp') == 0.64
    assert _snippets_table(snippet_base_dt=None).get_snippet_base_dt('chirp') is None
    assert _snippets_table(snippet_base_dt=np.float32(np.nan)).get_snippet_base_dt('chirp') is None


def test_dt_base_line_dict_is_rejected():
    with pytest.raises(TypeError, match='snippet_base_dt'):
        type('Snippets', (SnippetsTemplate,), dict(_dt_base_line_dict=dict(chirp=1.)))


# ---------------------------------------------------------------------------
# key_source
# ---------------------------------------------------------------------------

class _RestrictRecorder:
    """Relation recording `&` restrictions; calling it returns itself."""

    def __init__(self, name):
        self.name = name
        self.restrictions = []

    def __call__(self):
        return self

    def __and__(self, other):
        self.restrictions.append(other)
        return self

    def proj(self):
        return ('proj', self.name)


@pytest.mark.parametrize('template, restriction', [
    (SnippetsTemplate, 'isrepeated=1'), (GroupSnippetsTemplate, "trial_info!='None'")])
def test_key_source_restricts_to_stimuli(template, restriction):
    pp, stim = _RestrictRecorder('pp'), _RestrictRecorder('stim')
    table = make_fake(template, ['key_source'], preprocesstraces_table=pp, stimulus_table=stim)
    assert table.key_source == ('proj', 'pp')
    assert stim.restrictions == [restriction]
    assert pp.restrictions == [stim]


@pytest.mark.parametrize('template', [SnippetsTemplate, GroupSnippetsTemplate])
def test_key_source_unbound_tables_returns_none(template):
    table = make_fake(template, ['key_source'], preprocesstraces_table=None, stimulus_table=None)
    assert table.key_source is None


# ---------------------------------------------------------------------------
# GroupSnippetsTemplate.make
# ---------------------------------------------------------------------------

MB_TRIAL_INFO = [dict(name=d, ntrigger=1) for d in [0, 180, 45, 225, 90, 270, 135, 315]]


def _group_table(n, triggertimes, trial_info, dt=0.1, t0=0., stim_dict=None, pad_trace=False):
    return make_fake(
        GroupSnippetsTemplate, ['make'],
        stimulus_table=FakeRel(dict(trial_info=trial_info, stim_dict=stim_dict)),
        presentation_table=FakeRel(dict(triggertimes=np.asarray(triggertimes, dtype=float))),
        preprocesstraces_table=FakeRel(dict(pp_trace_t0=t0, pp_trace_dt=dt,
                                            pp_trace=np.arange(n, dtype=float))),
        _pad_trace=pad_trace)


def test_group_make_moving_bar_two_repetitions():
    # 8 directions x 2 repetitions, one trigger per direction every 1 s; trace ends 1 s after the last trigger
    triggertimes = np.arange(16.)
    table = _group_table(n=160, triggertimes=triggertimes, trial_info=MB_TRIAL_INFO)
    table.make(dict(KEY))
    row = table.inserted[0]

    assert sorted(row['snippets']) == sorted([d['name'] for d in MB_TRIAL_INFO])
    assert row['snippets_dt'] == 0.1
    assert not row['droppedlastrep_flag']
    for i, info in enumerate(MB_TRIAL_INFO):
        name = info['name']
        tt = np.array([i, i + 8.])
        assert row['snippets'][name].shape == (10, 2)
        np.testing.assert_array_equal(row['snippets'][name], np.round(tt * 10)[None, :] + np.arange(10)[:, None])
        np.testing.assert_allclose(row['snippets_t0'][name], tt)
        np.testing.assert_array_equal(row['triggertimes_snippets'][name], [tt])


def test_group_make_trigger_delay_shifts_the_window():
    triggertimes = np.arange(8.)
    table = _group_table(n=90, triggertimes=triggertimes, trial_info=MB_TRIAL_INFO,
                         stim_dict=dict(trigger_delay=0.3))
    table.make(dict(KEY))
    row = table.inserted[0]
    for i, info in enumerate(MB_TRIAL_INFO):
        np.testing.assert_allclose(row['snippets_t0'][info['name']], [i + 0.3])
        np.testing.assert_array_equal(row['triggertimes_snippets'][info['name']], [[i]])
        assert row['snippets'][info['name']][0, 0] == i * 10 + 3


def test_group_make_groups_with_several_triggers_and_repeated_names():
    trial_info = [dict(name='A', ntrigger=2), dict(name='_', ntrigger=1), dict(name='B', ntrigger=2),
                  dict(name='_', ntrigger=1)]
    triggertimes = np.arange(12.)  # 2 repetitions of 6 triggers
    table = _group_table(n=130, triggertimes=triggertimes, trial_info=trial_info)
    table.make(dict(KEY))
    row = table.inserted[0]
    # One snippet per group and repetition spanning its two triggers; '_' appears twice per repetition
    assert row['snippets']['A'].shape == (20, 2)
    np.testing.assert_array_equal(row['triggertimes_snippets']['A'], [[0., 6.], [1., 7.]])
    np.testing.assert_array_equal(row['triggertimes_snippets']['B'], [[3., 9.], [4., 10.]])
    assert row['snippets']['_'].shape[1] == 4
    np.testing.assert_allclose(row['snippets_t0']['_'], [2., 5., 8., 11.])


def test_group_make_incomplete_last_repetition():
    # Second repetition stops after 3 of 8 directions
    triggertimes = np.arange(11.)
    table = _group_table(n=110, triggertimes=triggertimes, trial_info=MB_TRIAL_INFO)
    table.make(dict(KEY), allow_incomplete=True)
    row = table.inserted[0]
    assert row['snippets'][0].shape == (10, 2)
    assert row['snippets'][45].shape == (10, 2)  # last direction of the second repetition
    assert row['snippets'][225].shape == (10, 1)
    assert not row['droppedlastrep_flag']  # groups are dropped one by one, not the repetition


def test_group_make_disallow_incomplete_raises():
    table = _group_table(n=110, triggertimes=np.arange(11.), trial_info=MB_TRIAL_INFO)
    with pytest.raises(IndexError):
        table.make(dict(KEY), allow_incomplete=False)
    assert table.inserted == []


# ---------------------------------------------------------------------------
# GroupSnippetsTemplate.plot1
# ---------------------------------------------------------------------------

def test_group_plot1(monkeypatch):
    rng = np.random.default_rng(0)
    snippets = {'A': rng.normal(size=(10, 3)), 'B': rng.normal(size=(12, 3))}
    row = dict(snippets=snippets, snippets_dt=0.1, snippets_t0={'A': np.array([0., 3., 6.]), 'B': np.array([1., 4., 7.])},
               triggertimes_snippets={'A': np.array([[0., 3., 6.]]), 'B': np.array([[1., 4., 7.]])})

    class Table(FakeRel):
        plot1 = GroupSnippetsTemplate.plot1

    monkeypatch.setattr(snippets_module, 'get_primary_key', lambda table, key: dict(KEY))
    fig, axs = Table(row).plot1(xlim=(0, 9))
    try:
        assert set(axs) == {'all', 'A', 'B'}
        assert axs['all'].get_xlim() == (0, 9)
        assert len(axs['A'].lines) == 3 and len(axs['B'].lines) == 3
        assert axs['A'].get_title().startswith('A: mean(cc)=')
    finally:
        plt.close(fig)
