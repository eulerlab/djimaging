"""DNoiseTraceParamsTemplate / DNoiseTraceTemplate on synthetic noise data (fake relations, no database).

The helpers (`prepare_noise_data` and its parts) are tested in tests/utils/test_preprocess_rf_utils.py; here we test
what `make` does with them: which frame each output sample is aligned to, dt/t0, the stored dtypes and `plot1`.
"""
import warnings

import matplotlib
import numpy as np
import pytest
from matplotlib.collections import LineCollection

from djimaging.tables.receptivefield import noise_traces
from djimaging.tables.receptivefield.noise_traces import DNoiseTraceParamsTemplate, DNoiseTraceTemplate
from tests.tables._fake_dj import FakeRel, make_fake

matplotlib.use('Agg')

STIM_DT = 0.2
STIM_T0 = 1.0
TRACE_DT = 0.01
TRACE_T0 = 0.005  # Half a sample off the frame borders, so that every sample lies clearly inside one frame.


def _noise_stim(n_frames=200, shape=(3, 4), seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((n_frames,) + shape) > 0.5).astype(np.uint8)


def _trace_following_pixel(stim, triggertimes, nframes_per_trigger=1, t_end_extra=1.0):
    """Trace that is, at every sample time, 1 + the value of pixel (0, 0) of the frame on screen (0 outside)."""
    frame_dt = np.mean(np.diff(triggertimes)) / nframes_per_trigger
    t_end = triggertimes[0] + stim.shape[0] * frame_dt + t_end_extra
    tracetime = TRACE_T0 + np.arange(int(np.round((t_end - TRACE_T0) / TRACE_DT))) * TRACE_DT
    frame = np.floor((tracetime - triggertimes[0]) / frame_dt).astype(int)
    inside = (frame >= 0) & (frame < stim.shape[0])
    trace = np.zeros(tracetime.size)
    trace[inside] = 1. + stim[frame[inside], 0, 0]
    return trace


def _params(**kwargs):
    params = dict(fupsample_trace=1, fupsample_stim=1, fit_kind='trace', lowpass_cutoff=0.,
                  pre_blur_sigma_s=0., post_blur_sigma_s=0., ref_time='stim')
    params.update(kwargs)
    return params


def _table(stim, triggertimes, trace, stim_dict=None, trace_dt=TRACE_DT, trace_t0=TRACE_T0, methods=('make',),
           **params):
    return make_fake(
        DNoiseTraceTemplate, list(methods), _traces_prefix='pp_',
        stimulus_table=FakeRel(dict(stim_trace=stim, stim_dict={} if stim_dict is None else stim_dict)),
        presentation_table=FakeRel(dict(triggertimes=triggertimes)),
        traces_table=FakeRel(dict(pp_trace_t0=trace_t0, pp_trace_dt=trace_dt, pp_trace=trace)),
        params_table=FakeRel(_params(**params)))


def _make(table, key=None):
    key = dict(roi_id=1) if key is None else key
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        table.make(key)
    assert len(table.inserted) == 1
    return table.inserted[0]


# --- DNoiseTraceParamsTemplate ---

def _params_table(stim_names=('noise', 'noise_2')):
    table = make_fake(DNoiseTraceParamsTemplate, ['add_default'])
    table.inserted = []
    table.insert1 = lambda row, **kwargs: table.inserted.append((dict(row), kwargs))
    table.stimulus_table = FakeRel(rows=[dict(stim_name=s) for s in stim_names])
    return table


def test_params_add_default_all_noise_stimuli():
    table = _params_table()
    table.add_default()
    assert [row['stim_name'] for row, _ in table.inserted] == ['noise', 'noise_2']
    row, kwargs = table.inserted[0]
    assert row == dict(stim_name='noise', dnoise_params_id=1, fit_kind='gradient', ref_time='stim',
                       fupsample_trace=10, fupsample_stim=10, lowpass_cutoff=0, pre_blur_sigma_s=0,
                       post_blur_sigma_s=0)
    assert kwargs == dict(skip_duplicates=False)


def test_params_add_default_given_stimuli_and_values():
    table = _params_table()
    table.add_default(stim_names=['dn'], dnoise_params_id=3, fit_kind='trace', ref_time='trace',
                      fupsample_trace=2, fupsample_stim=1, lowpass_cutoff=3., pre_blur_sigma_s=0.1,
                      post_blur_sigma_s=0.2, skip_duplicates=True)
    assert table.inserted == [(dict(stim_name='dn', dnoise_params_id=3, fit_kind='trace', ref_time='trace',
                                    fupsample_trace=2, fupsample_stim=1, lowpass_cutoff=3., pre_blur_sigma_s=0.1,
                                    post_blur_sigma_s=0.2), dict(skip_duplicates=True))]
    # The stimulus table is not needed then; the per-stimulus rows do not share the key dict.
    table = _params_table()
    table.add_default(stim_names=['a', 'b'])
    assert [row['stim_name'] for row, _ in table.inserted] == ['a', 'b']


def test_params_definition_references_stimulus_table():
    definition = vars(DNoiseTraceParamsTemplate)['definition'].fget(None)
    assert '-> self.stimulus_table' in definition
    for attr in ['dnoise_params_id', 'fit_kind', 'fupsample_trace', 'fupsample_stim', 'ref_time']:
        assert attr in definition


# --- DNoiseTraceTemplate.key_source ---

class _Expr:
    """Records the relational expression built by key_source."""

    def __init__(self, name):
        self.name = name

    def __call__(self):
        return self

    def proj(self):
        return _Expr(f"{self.name}.proj()")

    def __mul__(self, other):
        return _Expr(f"({self.name} * {other.name})")

    def __and__(self, other):
        return _Expr(f"({self.name} & {other if isinstance(other, str) else other.name})")


def test_key_source_restricts_to_noise_stimuli():
    key_source = vars(DNoiseTraceTemplate)['key_source'].fget
    table = make_fake(DNoiseTraceTemplate, [], params_table=_Expr('P'), traces_table=_Expr('T'),
                      stimulus_table=_Expr('S'))
    assert key_source(table).name == "((P * T.proj()) & (S & stim_family = 'noise'))"
    # Unbound upstream tables: no key source instead of an error.
    assert key_source(make_fake(DNoiseTraceTemplate, [], params_table=None, traces_table=None,
                                stimulus_table=None)) is None


def test_definition_references_upstream_tables():
    definition = vars(DNoiseTraceTemplate)['definition'].fget(None)
    assert '-> self.traces_table' in definition and '-> self.params_table' in definition
    for attr in ['trace', 'stim_idxs', 'noise_dt', 'noise_t0', 'dt_rel_error']:
        assert attr in definition


# --- DNoiseTraceTemplate.make ---

def _check_alignment(entry, stim, trace_values=None):
    """Every output sample must be (proportional to) 1 + pixel (0, 0) of the frame `stim_idxs` points to."""
    trace, stim_idxs = entry['trace'], entry['stim_idxs']
    assert trace.shape == stim_idxs.shape
    expected = 1. + stim[stim_idxs, 0, 0] if trace_values is None else trace_values
    np.testing.assert_allclose(trace * np.std(expected), expected, rtol=1e-5)


def test_make_ref_time_stim_aligns_frames():
    stim = _noise_stim()
    triggertimes = STIM_T0 + np.arange(stim.shape[0]) * STIM_DT
    entry = _make(_table(stim, triggertimes, _trace_following_pixel(stim, triggertimes), ref_time='stim'))

    np.testing.assert_array_equal(entry['stim_idxs'], np.arange(stim.shape[0]))
    _check_alignment(entry, stim)
    assert entry['noise_dt'] == pytest.approx(STIM_DT)
    assert entry['noise_t0'] == pytest.approx(STIM_T0)
    assert entry['dt_rel_error'] == pytest.approx(0., abs=1e-6)
    assert entry['trace'].dtype == np.float32 and entry['stim_idxs'].dtype == np.uint16
    assert entry['roi_id'] == 1


def test_make_ref_time_stim_upsampled_stimulus():
    stim = _noise_stim()
    triggertimes = STIM_T0 + np.arange(stim.shape[0]) * STIM_DT
    entry = _make(_table(stim, triggertimes, _trace_following_pixel(stim, triggertimes), ref_time='stim',
                         fupsample_stim=10, fupsample_trace=1))

    np.testing.assert_array_equal(entry['stim_idxs'], np.repeat(np.arange(stim.shape[0]), 10))
    _check_alignment(entry, stim)
    assert entry['noise_dt'] == pytest.approx(STIM_DT / 10)
    assert entry['noise_t0'] == pytest.approx(STIM_T0)


def test_make_ref_time_trace_aligns_frames():
    stim = _noise_stim()
    triggertimes = STIM_T0 + np.arange(stim.shape[0]) * STIM_DT
    entry = _make(_table(stim, triggertimes, _trace_following_pixel(stim, triggertimes), ref_time='trace'))

    stim_idxs = entry['stim_idxs']
    # One sample per trace sample within the stimulus, each frame shown for STIM_DT / TRACE_DT samples.
    np.testing.assert_array_equal(np.bincount(stim_idxs), np.full(stim.shape[0], 20))
    assert np.all(np.diff(stim_idxs.astype(int)) >= 0)
    _check_alignment(entry, stim)
    assert entry['noise_dt'] == pytest.approx(TRACE_DT)
    assert entry['noise_t0'] == pytest.approx(STIM_T0 + TRACE_T0)


def test_make_several_frames_per_trigger():
    stim = _noise_stim()
    nframes_per_trigger = 2
    triggertimes = STIM_T0 + np.arange(stim.shape[0] // nframes_per_trigger) * STIM_DT * nframes_per_trigger
    trace = _trace_following_pixel(stim, triggertimes, nframes_per_trigger=nframes_per_trigger)
    entry = _make(_table(stim, triggertimes, trace, stim_dict=dict(nframes_per_trigger=nframes_per_trigger),
                         ref_time='stim'))

    np.testing.assert_array_equal(entry['stim_idxs'], np.arange(stim.shape[0]))
    _check_alignment(entry, stim)
    assert entry['noise_dt'] == pytest.approx(STIM_DT)


def test_make_fewer_triggers_than_frames_uses_first_frames():
    stim = _noise_stim()
    triggertimes = STIM_T0 + np.arange(150) * STIM_DT
    entry = _make(_table(stim, triggertimes, _trace_following_pixel(stim[:150], triggertimes), ref_time='stim'))
    np.testing.assert_array_equal(entry['stim_idxs'], np.arange(150))
    _check_alignment(entry, stim)


def test_make_more_triggers_than_frames_raises():
    stim = _noise_stim(n_frames=100)
    triggertimes = STIM_T0 + np.arange(101) * STIM_DT
    table = _table(stim, triggertimes, np.ones(5000))
    with pytest.raises(ValueError, match='More triggertimes'):
        table.make(dict(roi_id=1))
    assert table.inserted == []


@pytest.mark.parametrize('shape', [(), (5,), (3, 4, 2)])
def test_make_stimulus_dimensions(shape):
    """Only the frame axis of the stimulus is used: 1-D (full field), 2-D and 4-D stimuli work alike."""
    stim3d = _noise_stim()
    triggertimes = STIM_T0 + np.arange(stim3d.shape[0]) * STIM_DT
    trace = _trace_following_pixel(stim3d, triggertimes)
    stim = np.broadcast_to(stim3d[:, 0, 0].reshape((-1,) + (1,) * len(shape)), (stim3d.shape[0],) + shape)
    entry = _make(_table(stim.copy(), triggertimes, trace, ref_time='stim'))
    np.testing.assert_array_equal(entry['stim_idxs'], np.arange(stim.shape[0]))
    _check_alignment(entry, stim3d)


@pytest.mark.parametrize('dtype', [np.int16, np.int32, np.float32])
@pytest.mark.parametrize('fit_kind', ['trace', 'gradient'])
def test_make_trace_dtype_does_not_matter(dtype, fit_kind):
    stim = _noise_stim()
    triggertimes = STIM_T0 + np.arange(stim.shape[0]) * STIM_DT
    trace = 100 * _trace_following_pixel(stim, triggertimes)
    ref = _make(_table(stim, triggertimes, trace, ref_time='stim', fit_kind=fit_kind, fupsample_trace=2))
    entry = _make(_table(stim, triggertimes, trace.astype(dtype), ref_time='stim', fit_kind=fit_kind,
                         fupsample_trace=2))
    np.testing.assert_allclose(entry['trace'], ref['trace'], rtol=1e-5)


def test_make_gradient_is_positive_part_of_derivative():
    stim = _noise_stim()
    triggertimes = STIM_T0 + np.arange(stim.shape[0]) * STIM_DT
    trace = _trace_following_pixel(stim, triggertimes)
    entry = _make(_table(stim, triggertimes, trace, ref_time='trace', fit_kind='gradient'))
    assert np.all(entry['trace'] >= 0)
    # Only frame onsets where pixel (0, 0) turns on increase the trace (ignoring float noise of the resampling;
    # sample 0 is the step from the zero trace before the stimulus).
    trace_on = entry['trace'] > 1e-6
    trace_on[0] = False
    stim_idxs = entry['stim_idxs'].astype(int)
    onsets = np.flatnonzero(np.diff(stim_idxs) > 0) + 1
    turns_on = onsets[(stim[stim_idxs[onsets], 0, 0] == 1) & (stim[stim_idxs[onsets] - 1, 0, 0] == 0)]
    np.testing.assert_array_equal(np.flatnonzero(trace_on), turns_on)
    np.testing.assert_allclose(entry['trace'][trace_on], entry['trace'][turns_on[0]], rtol=1e-5)


@pytest.mark.xfail(strict=True, reason="BUG: stim_idxs cast to uint16 wraps around for stimuli with > 65535 frames")
def test_make_stim_idxs_beyond_uint16(monkeypatch):
    """Stimuli with more than 2**16 frames must not wrap around in the stored stimulus indexes."""
    n_frames = 70_000

    def fake_prepare_noise_data(stim, triggertimes, trace, tracetime, **kwargs):
        return stim, np.ones(stim.size), STIM_DT, STIM_T0, 0.

    monkeypatch.setattr(noise_traces, 'prepare_noise_data', fake_prepare_noise_data)
    stim = np.zeros((n_frames, 1, 1), dtype=np.uint8)
    entry = _make(_table(stim, np.arange(n_frames) * STIM_DT, np.ones(10)))
    np.testing.assert_array_equal(entry['stim_idxs'], np.arange(n_frames))


# --- DNoiseTraceTemplate.plot1 ---

class _PlotTable:
    """Fake DNoiseTrace that plots its own (single) entry."""
    plot1 = vars(DNoiseTraceTemplate)['plot1']
    primary_key = ['roi_id', 'dnoise_params_id']

    def __init__(self, base, entry):
        self.__dict__.update({k: v for k, v in vars(base).items() if k != 'inserted'})
        self._traces_prefix = 'pp_'
        self.entry = entry

    def __and__(self, key):
        return FakeRel(self.entry)

    def proj(self):
        return FakeRel(dict(roi_id=self.entry['roi_id'], dnoise_params_id=1))


@pytest.mark.parametrize('dtype', [
    np.uint8, bool,
    pytest.param(np.float32, marks=pytest.mark.xfail(strict=True, reason="BUG: plot1 marks only increasing frames")),
    pytest.param(np.int8, marks=pytest.mark.xfail(strict=True, reason="BUG: plot1 marks only increasing frames")),
])
def test_plot1_marks_every_stimulus_change(dtype):
    import matplotlib.pyplot as plt

    n_frames = 50
    stim = (np.arange(n_frames) % 2).astype(dtype).reshape(-1, 1, 1)  # Changes on every frame, up and down
    triggertimes = STIM_T0 + np.arange(n_frames) * STIM_DT
    base = _table(stim, triggertimes, _trace_following_pixel(stim, triggertimes), ref_time='stim')
    entry = _make(base)
    entry['dnoise_params_id'] = 1

    plt.close('all')
    _PlotTable(base, entry).plot1(key=dict(roi_id=1, dnoise_params_id=1, other=3), xlim=(0, 5))
    fig = plt.gcf()
    n_lines = [sum(len(c.get_segments()) for c in ax.collections if isinstance(c, LineCollection))
               for ax in fig.axes]
    plt.close(fig)
    assert max(n_lines) == n_frames - 1


def test_plot1_without_key_picks_an_entry():
    import matplotlib.pyplot as plt

    stim = _noise_stim(n_frames=40)
    triggertimes = STIM_T0 + np.arange(40) * STIM_DT
    base = _table(stim, triggertimes, _trace_following_pixel(stim, triggertimes), ref_time='stim')
    entry = _make(base)
    plt.close('all')
    _PlotTable(base, entry).plot1()
    assert len(plt.gcf().axes) == 4
    plt.close('all')
