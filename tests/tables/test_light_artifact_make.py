"""Tests for LightArtifactTemplate table methods (key_source, make, plot1) with fake relations.

The stack loader and the store path are replaced by synthetic stacks of shape (x, y, frames). ``make`` takes the
first pixel of every scan line as the light artifact (frame by frame, line by line, one value per line), cuts it into
stimulus repetitions at the triggers, averages them and scales the mean to [0, 1]. The stimulator delay of the
light artifact is measured elsewhere (tests/utils/test_light_artifact.py, LightArtifactDelay).
"""
import contextlib

import matplotlib

matplotlib.use('Agg')

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

from djimaging.tables.misc import light_artifact as la_module  # noqa: E402
from djimaging.tables.misc.light_artifact import LightArtifactTemplate  # noqa: E402
from tests.tables._fake_dj import FakeRel, make_fake  # noqa: E402

KEY = dict(experimenter='x', date='2026-01-01', exp_num=1, field='f1', stim_name='chirp', condition='c1')

NX, NY = 4, 10
LINE_DUR = 0.01  # s -> 0.1 s per frame


def _stack_from_artifact(artifact, n_y=NY, n_x=NX, rng=None):
    """Stack (x, y, frames) whose first column holds `artifact` (one value per line, frame by frame, line by line),
    other columns random noise."""
    artifact = np.asarray(artifact, dtype=float)
    n_t = artifact.size // n_y
    rng = np.random.default_rng(0) if rng is None else rng
    stack = rng.normal(1000., 300., size=(n_x, n_y, n_t))
    stack[0] = artifact[:n_t * n_y].reshape(n_t, n_y).T
    return stack


def _table(monkeypatch, stacks, triggertimes, ntrigger_rep=2, line_duration=LINE_DUR, stack_names=('wDataCh0', None),
           from_raw_data=False, use_main_channel=True):
    calls = dict()

    @contextlib.contextmanager
    def fake_local_path(value, store=None):
        calls['local_path'] = (value, store)
        yield f"/local/{value}"

    def fake_load_stacks(filepath, from_raw_data, ch_names=('wDataCh0', 'wDataCh1')):
        calls['load_stacks'] = (filepath, from_raw_data, tuple(ch_names))
        return {name: stacks[name] for name in ch_names}, dict()

    monkeypatch.setattr(la_module, 'local_path', fake_local_path)
    monkeypatch.setattr(la_module.read_utils, 'load_stacks', fake_load_stacks)

    presentation = FakeRel(dict(KEY, pres_data_file='exp/pres.h5', triggertimes=np.asarray(triggertimes, float)),
                           ScanInfo=FakeRel(dict(KEY, line_duration=line_duration)),
                           _filepath_store='reference')
    table = make_fake(
        LightArtifactTemplate, ['make', 'key_source', 'plot1'],
        presentation_table=presentation,
        raw_params_table=FakeRel(dict(from_raw_data=from_raw_data)),
        stimulus_table=FakeRel(dict(stim_name='chirp', ntrigger_rep=ntrigger_rep)),
        userinfo_table=FakeRel(get_stack_names=lambda key: stack_names),
        _use_main_channel=use_main_channel)
    return table, calls


def _make(monkeypatch, artifact, triggertimes, **kwargs):
    stacks = kwargs.pop('stacks', None) or {'wDataCh0': _stack_from_artifact(artifact)}
    table, calls = _table(monkeypatch, stacks, triggertimes, **kwargs)
    table.make(dict(KEY))
    assert len(table.inserted) == 1
    return table.inserted[0], calls


def _square_artifact(n_lines, period=2., on=(0.5, 1.5), low=200., high=900., t0=0.):
    """Light artifact that is `high` during `on` (s after each repetition start at t0 + k * period), else `low`."""
    t = np.arange(n_lines) * LINE_DUR - t0
    phase = np.mod(t, period)
    return np.where((phase >= on[0]) & (phase < on[1]), high, low)


# ---------------------------------------------------------------------------
# key_source
# ---------------------------------------------------------------------------

def test_key_source_is_presentation_projection():
    proj = object()
    presentation = FakeRel()
    presentation.proj = lambda *a, **k: proj
    table = make_fake(LightArtifactTemplate, ['key_source'], presentation_table=presentation)
    assert table.key_source is proj


def test_key_source_none_without_bound_presentation_table():
    table = make_fake(LightArtifactTemplate, ['key_source'], presentation_table=None)
    assert table.key_source is None


# ---------------------------------------------------------------------------
# make
# ---------------------------------------------------------------------------

def test_make_inserts_key_and_mean_of_repetitions_scaled_to_zero_one(monkeypatch):
    # 3 repetitions of 2 s (two triggers each, 1 s apart); light ON from 0.5 to 1.5 s after each repetition start
    artifact = _square_artifact(600)
    row, _ = _make(monkeypatch, artifact, triggertimes=[0., 1., 2., 3., 4., 5.])

    assert {k: row[k] for k in KEY} == KEY
    assert set(row) == set(KEY) | {'light_artifact', 'triggertimes_rel'}
    expected = (_square_artifact(200) - 200.) / 700.
    np.testing.assert_allclose(row['light_artifact'], expected)
    np.testing.assert_allclose(row['triggertimes_rel'], [0., 1.])
    assert row['light_artifact'].ndim == 1
    assert row['triggertimes_rel'].shape == (2,)


def test_make_reads_lines_frame_by_frame_line_by_line(monkeypatch):
    # A ramp over lines (value == line index across frames): the cut snippets must be ramps again
    artifact = np.arange(600, dtype=float)
    row, _ = _make(monkeypatch, artifact, triggertimes=[0., 1., 2., 3., 4., 5.])
    np.testing.assert_allclose(row['light_artifact'], np.linspace(0., 1., 200))


def test_make_ignores_pixels_other_than_the_first_of_each_line(monkeypatch):
    artifact = _square_artifact(600)
    rng = np.random.default_rng(1)
    stack_a = _stack_from_artifact(artifact, rng=rng)
    stack_b = stack_a.copy()
    stack_b[1:] = rng.normal(0., 1e4, size=stack_b[1:].shape)
    row_a, _ = _make(monkeypatch, artifact, [0., 1., 2., 3., 4., 5.], stacks={'wDataCh0': stack_a})
    row_b, _ = _make(monkeypatch, artifact, [0., 1., 2., 3., 4., 5.], stacks={'wDataCh0': stack_b})
    np.testing.assert_array_equal(row_a['light_artifact'], row_b['light_artifact'])


def test_make_averages_repetitions(monkeypatch):
    # Repetition k has ON amplitude 300 * (k + 1) over a baseline of 100: the mean has amplitude 600
    n_rep_lines = 200
    reps = [np.where(_square_artifact(n_rep_lines) > 500., 100. + 300. * (k + 1), 100.) for k in range(3)]
    artifact = np.concatenate(reps)
    row, _ = _make(monkeypatch, artifact, triggertimes=[0., 1., 2., 3., 4., 5.])
    mean = np.mean(reps, axis=0)
    np.testing.assert_allclose(row['light_artifact'], (mean - mean.min()) / (mean.max() - mean.min()))


def test_make_dark_artifact_keeps_sign(monkeypatch):
    # The light artifact is lower while the light is ON (inverted channel): the scaled mean is low there, not high
    artifact = _square_artifact(600, low=900., high=200.)
    row, _ = _make(monkeypatch, artifact, triggertimes=[0., 1., 2., 3., 4., 5.])
    on = _square_artifact(200) > 500.
    np.testing.assert_allclose(row['light_artifact'][on], 0.)
    np.testing.assert_allclose(row['light_artifact'][~on], 1.)


def test_make_aligns_repetitions_to_trigger_times_with_offset(monkeypatch):
    # Recording starts before the stimulus: first trigger at 0.73 s (between lines); triggers 1 s apart
    t0 = 0.73
    artifact = _square_artifact(700, t0=t0)
    triggertimes = t0 + np.arange(6.)
    row, _ = _make(monkeypatch, artifact, triggertimes=triggertimes)
    # Each snippet starts at the line closest to its trigger (0.73 s -> line 73)
    expected = (_square_artifact(200) - 200.) / 700.
    np.testing.assert_allclose(row['light_artifact'], expected)
    np.testing.assert_allclose(row['triggertimes_rel'], [0., 1.])


def test_make_triggertimes_rel_is_mean_over_repetitions(monkeypatch):
    # The second trigger of each repetition jitters around 0.8 s after the first
    artifact = _square_artifact(600)
    triggertimes = [0., 0.78, 2., 2.80, 4., 4.82]
    row, _ = _make(monkeypatch, artifact, triggertimes=triggertimes, ntrigger_rep=2)
    np.testing.assert_allclose(row['triggertimes_rel'], [0., 0.8])


def test_make_drops_incomplete_last_repetition(monkeypatch):
    # The recording stops 0.5 s into the third repetition: the mean is taken over the two complete ones
    artifact = np.concatenate([_square_artifact(400), np.full(50, 5000.)])
    row, _ = _make(monkeypatch, artifact, triggertimes=[0., 1., 2., 3., 4., 5.])
    np.testing.assert_allclose(row['light_artifact'], (_square_artifact(200) - 200.) / 700.)
    np.testing.assert_allclose(row['triggertimes_rel'], [0., 1.])


def test_make_single_trigger_per_repetition(monkeypatch):
    artifact = _square_artifact(600)
    row, _ = _make(monkeypatch, artifact, triggertimes=[0., 2., 4.], ntrigger_rep=1)
    np.testing.assert_allclose(row['light_artifact'], (_square_artifact(200) - 200.) / 700.)
    np.testing.assert_allclose(row['triggertimes_rel'], [0.])


def test_make_constant_artifact_gives_zeros(monkeypatch):
    row, _ = _make(monkeypatch, np.full(600, 321.), triggertimes=[0., 1., 2., 3., 4., 5.])
    np.testing.assert_array_equal(row['light_artifact'], np.zeros(200))
    assert np.all(np.isfinite(row['light_artifact']))


def test_make_integer_stack(monkeypatch):
    artifact = _square_artifact(600)
    stack = _stack_from_artifact(artifact).astype(np.uint16)
    row, _ = _make(monkeypatch, artifact, [0., 1., 2., 3., 4., 5.], stacks={'wDataCh0': stack})
    np.testing.assert_allclose(row['light_artifact'], (_square_artifact(200) - 200.) / 700.)
    assert row['light_artifact'].dtype.kind == 'f'


def test_make_line_duration_sets_time_base(monkeypatch):
    # Same lines, twice the line duration: a repetition of 2 s now holds 100 lines
    artifact = _square_artifact(600)
    row, _ = _make(monkeypatch, artifact, triggertimes=[0., 2., 4.], ntrigger_rep=1, line_duration=2 * LINE_DUR)
    assert row['light_artifact'].shape == (100,)


def test_make_loads_main_channel_from_presentation_file(monkeypatch):
    artifact = _square_artifact(600)
    _, calls = _make(monkeypatch, artifact, [0., 1., 2., 3., 4., 5.], from_raw_data=True)
    assert calls['local_path'] == ('exp/pres.h5', 'reference')
    assert calls['load_stacks'] == ('/local/exp/pres.h5', True, ('wDataCh0',))


def test_make_alternative_channel(monkeypatch):
    main = _stack_from_artifact(np.full(600, 7.))
    alt = _stack_from_artifact(_square_artifact(600))
    row, calls = _make(monkeypatch, None, [0., 1., 2., 3., 4., 5.], stacks={'wDataCh0': main, 'wDataCh1': alt},
                       stack_names=('wDataCh0', 'wDataCh1'), use_main_channel=False)
    assert calls['load_stacks'][2] == ('wDataCh1',)
    np.testing.assert_allclose(row['light_artifact'], (_square_artifact(200) - 200.) / 700.)


def test_make_alternative_channel_missing_raises(monkeypatch):
    stacks = {'wDataCh0': _stack_from_artifact(_square_artifact(600))}
    table, calls = _table(monkeypatch, stacks, [0., 1., 2., 3., 4., 5.], stack_names=('wDataCh0', None),
                          use_main_channel=False)
    with pytest.raises(ValueError, match='alternative channel'):
        table.make(dict(KEY))
    assert table.inserted == []
    assert 'load_stacks' not in calls


def test_make_no_triggers_raises(monkeypatch):
    stacks = {'wDataCh0': _stack_from_artifact(_square_artifact(600))}
    table, _ = _table(monkeypatch, stacks, [])
    with pytest.raises(ValueError, match='No trigger times'):
        table.make(dict(KEY))
    assert table.inserted == []


# ---------------------------------------------------------------------------
# plot1
# ---------------------------------------------------------------------------

def test_plot1_plots_artifact_over_time_and_trigger_lines(monkeypatch):
    light_artifact = np.linspace(0., 1., 200)
    table = make_fake(
        LightArtifactTemplate, ['plot1'],
        presentation_table=FakeRel(ScanInfo=FakeRel(dict(KEY, line_duration=LINE_DUR))))
    table.__class__.__and__ = lambda self, other: FakeRel(
        dict(KEY, light_artifact=light_artifact, triggertimes_rel=np.array([0., 1.])))
    monkeypatch.setattr(la_module, 'get_primary_key', lambda tab, key=None: dict(KEY))
    monkeypatch.setattr(plt, 'show', lambda *a, **k: None)

    table.plot1(dict(KEY))

    ax = plt.gcf().axes[0]
    line = ax.lines[0]
    np.testing.assert_allclose(line.get_xdata(), np.arange(200) * LINE_DUR)
    np.testing.assert_allclose(line.get_ydata(), light_artifact)
    segments = ax.collections[0].get_segments()
    np.testing.assert_allclose([s[0, 0] for s in segments], [0., 1.])
    np.testing.assert_allclose([s[:, 1] for s in segments], [[0., 1.], [0., 1.]])
    plt.close('all')
