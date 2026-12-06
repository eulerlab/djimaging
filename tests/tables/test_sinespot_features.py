"""Tests for SineSpotFeaturesTemplate and compute_sinespot_response_matrix, without a database.

Basic amplitude recovery, scale invariance and make() are tested in test_response_quality.py.
"""
import matplotlib

matplotlib.use('Agg')

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

from djimaging.tables.response.sinespot.sinespot_features import (  # noqa: E402
    SineSpotFeaturesTemplate, compute_sinespot_response_matrix)
from tests.tables._fake_dj import FakeRel, make_fake  # noqa: E402


def _trace(amps, fs=31.25, dt_cond=2.0, t_start=3.0, t0=0.0, on=0.05, off=1.2):
    """Trace with a box response of height amps[i] in [tt_i + on, tt_i + off) after each trigger tt_i."""
    amps = np.asarray(amps, dtype=float).ravel()
    t = t0 + np.arange(int((t_start + amps.size * dt_cond + 3.) * fs)) / fs
    triggertimes = t0 + t_start + np.arange(amps.size) * dt_cond
    trace = np.zeros(t.size)
    for amp, tt in zip(amps, triggertimes):
        trace[(t >= tt + on) & (t < tt + off)] += amp
    return trace, t, triggertimes


# ---------------------------------------------------------------- compute_sinespot_response_matrix

def test_response_matrix_trigger_grouping():
    """Trigger k belongs to repetition k // ntrigger_rep and condition k % ntrigger_rep."""
    amps = (np.arange(3)[:, None] * 10 + np.arange(1, 7)[None, :]).astype(float)  # (rep, cond), all distinct
    trace, t, triggertimes = _trace(amps)
    mat = compute_sinespot_response_matrix(trace, t, triggertimes, ntrigger_rep=6)
    assert mat.shape == (3, 6)
    np.testing.assert_allclose(mat * np.std(trace), amps, rtol=1e-6)


def test_response_matrix_single_rep():
    amps = np.array([[1., 2., 3., 4., 5., 6.]])
    trace, t, triggertimes = _trace(amps)
    mat = compute_sinespot_response_matrix(trace, t, triggertimes, ntrigger_rep=6)
    np.testing.assert_allclose(mat * np.std(trace), amps, rtol=1e-6)


def test_response_matrix_delay_is_added_to_triggers():
    """The response window starts `delay` after the trigger (positive delay = later)."""
    amps = np.tile([1., 2., 3., 4., 5., 6.], 2)
    trace, t, triggertimes = _trace(amps, on=0.5, off=0.9)
    late = compute_sinespot_response_matrix(trace, t, triggertimes, 6, delay=0.5, rep_dt=0.35)
    early = compute_sinespot_response_matrix(trace, t, triggertimes, 6, delay=0.0, rep_dt=0.35)
    np.testing.assert_allclose(late * np.std(trace), amps.reshape(2, 6), rtol=1e-6)
    np.testing.assert_allclose(early, 0.)


def test_response_matrix_median_over_rep_dt_window():
    """The response is the median over the rep_dt window: a short transient dominates only short windows."""
    amps = np.tile([1., 2., 3., 4., 5., 6.], 2)
    trace, t, triggertimes = _trace(amps, fs=10., on=0.0, off=0.3)  # 3 frames per transient
    short = compute_sinespot_response_matrix(trace, t, triggertimes, 6, delay=0.0, rep_dt=0.3)
    long = compute_sinespot_response_matrix(trace, t, triggertimes, 6, delay=0.0, rep_dt=1.0)
    np.testing.assert_allclose(short * np.std(trace), amps.reshape(2, 6), rtol=1e-6)
    np.testing.assert_allclose(long, 0.)


@pytest.mark.parametrize("rep_dt, n_frames", [(0.5, 5), (0.45, 5), (0.32, 4)])
def test_response_matrix_window_length_in_frames(rep_dt, n_frames):
    """The window holds ceil(rep_dt / dt) frames from the frame closest to trigger + delay."""
    fs = 10.
    t = np.arange(400) / fs
    triggertimes = 3.0 + np.arange(12) * 2.0
    trace = np.zeros(t.size)
    for tt in triggertimes:
        i0 = int(np.argmin(np.abs(t - tt)))
        trace[i0:i0 + 20] = np.arange(20)  # ramp after each trigger: median of n frames = (n - 1) / 2
    mat = compute_sinespot_response_matrix(trace, t, triggertimes, 6, delay=0.0, rep_dt=rep_dt)
    np.testing.assert_allclose(mat * np.std(trace), (n_frames - 1) / 2)


def test_response_matrix_triggers_between_frames():
    """Triggers need not fall on frame times; the closest frame starts the window."""
    amps = np.tile([1., 2., 3., 4., 5., 6.], 2)
    trace, t, triggertimes = _trace(amps)
    mat = compute_sinespot_response_matrix(trace, t, triggertimes + 0.5 / 31.25 - 1e-6, 6)
    np.testing.assert_allclose(mat * np.std(trace), amps.reshape(2, 6), rtol=1e-6)


@pytest.mark.xfail(strict=True, reason="BUG: fixed atol=0.05 s fails for frame rates below 10 Hz (e.g. 7.8 Hz)")
def test_response_matrix_low_frame_rate():
    """At 7.8125 Hz (dt=0.128 s) trigger + delay can be up to dt/2=0.064 s from the closest frame."""
    amps = np.tile([1., 2., 3., 4., 5., 6.], 2)
    fs = 7.8125
    trace, t, triggertimes = _trace(amps, fs=fs, on=0.0, off=1.5)
    triggertimes = triggertimes + 0.03  # trigger + delay is 0.058 s from the closest frame for some triggers
    mat = compute_sinespot_response_matrix(trace, t, triggertimes, 6, delay=0.1, rep_dt=0.8)
    np.testing.assert_allclose(mat * np.std(trace), amps.reshape(2, 6), rtol=1e-6)


def test_response_matrix_int_trace_like_float():
    amps = np.tile([10, 20, 30, 40, 50, 60], 2)
    trace, t, triggertimes = _trace(amps)
    mat_int = compute_sinespot_response_matrix(trace.astype(np.int16), t, triggertimes, 6)
    mat_float = compute_sinespot_response_matrix(trace, t, triggertimes, 6)
    np.testing.assert_allclose(mat_int, mat_float)


def test_response_matrix_unequal_trace_and_times_raises():
    amps = np.tile([1., 2., 3., 4., 5., 6.], 2)
    trace, t, triggertimes = _trace(amps)
    with pytest.raises((AssertionError, ValueError)):
        compute_sinespot_response_matrix(trace[:-5], t, triggertimes, 6)


# ---------------------------------------------------------------- table methods

def _features_table(trace, t, triggertimes, ntrigger_rep=6, **attrs):
    return make_fake(
        SineSpotFeaturesTemplate, ['make', 'plot1', 'plot'], _delay=0.1, _rep_dt=0.8,
        preprocesstraces_table=FakeRel(dict(trace_t0=t[0], trace_dt=t[1] - t[0], trace=trace)),
        presentation_table=FakeRel(dict(triggertimes=triggertimes)),
        stimulus_table=FakeRel(dict(ntrigger_rep=ntrigger_rep)), **attrs)


def test_make_mean_over_repetitions_and_trace_t0():
    """make() averages the repetitions per condition; tracetimes start at trace_t0."""
    amps = np.array([[1., .2, .5, .6, .7, .4],
                     [3., .4, .9, .2, .3, .2]])
    trace, t, triggertimes = _trace(amps, t0=12.3)
    table = _features_table(trace, t, triggertimes)
    table.make(dict(roi_id=1))
    entry = table.inserted[0]
    r = amps.mean(axis=0) / np.std(trace)
    for name, value in zip(['small', 'large', 'a', 'b', 'c', 'd'], r):
        assert entry[f'response_spot_{name}'] == pytest.approx(value)
    assert entry['surround_index'] == pytest.approx(r[1] - r[0])
    assert entry['offset_index'] == pytest.approx(np.max(r[2:]) - r[0])
    np.testing.assert_allclose(entry['response_rep_x_cond'] * np.std(trace), amps, rtol=1e-6)
    assert entry['roi_id'] == 1


def test_make_uses_class_delay_and_rep_dt():
    amps = np.tile([1., 2., 3., 4., 5., 6.], 2)
    trace, t, triggertimes = _trace(amps, on=0.5, off=0.9)
    table = _features_table(trace, t, triggertimes)
    table._delay, table._rep_dt = 0.5, 0.35
    table.make(dict(roi_id=1))
    assert table.inserted[0]['response_spot_small'] == pytest.approx(1. / np.std(trace))


class _RecRel(FakeRel):
    def __init__(self, log, name):
        super().__init__()
        self.log, self.name = log, name

    def proj(self, *args, **kwargs):
        self.log.append((self.name, 'proj'))
        return self

    def __and__(self, other):
        self.log.append((self.name, other if isinstance(other, str) else getattr(other, 'name', other)))
        return self


def test_key_source_restricts_to_sinespot():
    log = []
    table = make_fake(SineSpotFeaturesTemplate, ['key_source'],
                      preprocesstraces_table=_RecRel(log, 'traces'), stimulus_table=_RecRel(log, 'stim'))
    assert table.key_source is table.preprocesstraces_table
    assert ('stim', "stim_name = 'sinespot' or stim_family = 'sinespot'") in log
    assert ('traces', 'proj') in log
    assert ('traces', 'stim') in log


def test_key_source_none_when_unbound():
    table = make_fake(SineSpotFeaturesTemplate, ['key_source'], preprocesstraces_table=None, stimulus_table=None)
    assert table.key_source is None


def test_plot1_and_plot(monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda: None)
    amps = np.tile([1., 2., 3., 4., 5., 6.], 2)
    trace, t, triggertimes = _trace(amps)
    plotted = []
    table = _features_table(trace, t, triggertimes)
    table.preprocesstraces_table.plot1 = lambda: plotted.append(True)
    table.make(dict(roi_id=1))
    entry = table.inserted[0]
    table.primary_key = ['roi_id']

    type(table).__and__ = lambda self, other: FakeRel(entry)
    table.plot1(key=dict(roi_id=1, extra=0), plot_trace=True)
    assert plotted == [True]

    type(table).__and__ = lambda self, other: FakeRel(rows=[entry, dict(entry, roi_id=2)])
    table.plot()
    plt.close('all')
