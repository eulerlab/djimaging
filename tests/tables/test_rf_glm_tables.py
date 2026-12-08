"""RfGlm tables without a database: helpers, parameter preparation, the fit of all traces and the quality tables.

The GLM fit itself is tested in tests/utils/test_glm_utils.py and test_rfest_glm.py; here it is either stubbed or run
on tiny problems to check the layout of the stored RFs.
"""
import gc
import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

from djimaging.tables.receptivefield import glm
from djimaging.tables.receptivefield.fast_sta import FastStaParamsTemplate, FastStaTemplate
from djimaging.tables.receptivefield.glm import RfGlmParamsTemplate, RfGlmQualityDictTemplate, \
    RfGlmQualityParamsTemplate, RfGlmQualityTemplate, RfGlmTemplate, _MemmappedArrays, _rf_to_channels_first
from djimaging.utils.receptive_fields.glm_utils import ReceptiveFieldGLM
from tests.tables._fake_dj import FakeRel, make_fake

# rfest is optional (extra `rf`); only the basis projections need it
needs_rfest = pytest.mark.skipif(importlib.util.find_spec('rfest') is None, reason='rfest not installed')

FRAME_DT = 0.1


# _rf_to_channels_first and _to_entry
@pytest.mark.parametrize('dims', [(5, 3), (5, 4, 6, 2), (5, 4, 6, 3)])
def test_to_entry_and_channels_first_are_inverse_for_colors(dims):
    """The GLM returns (color, time, ...); stored is the fast STA layout (time, ..., color), and back for plotting."""
    n_colors = dims[-1]
    rf_glm = np.random.default_rng(0).normal(size=(n_colors,) + dims[:-1])
    model_dict = dict(n_colors=n_colors)

    entry = RfGlmTemplate._to_entry(rf_glm, dict(q=1), model_dict, sta_params=dict(dims=dims))

    assert entry['rf'].shape == dims and entry['rf'].dtype == np.float32
    for c in range(n_colors):
        np.testing.assert_allclose(entry['rf'][..., c], rf_glm[c], rtol=1e-6)
    assert entry['quality_dict'] == dict(q=1) and entry['model_dict'] is model_dict
    np.testing.assert_allclose(_rf_to_channels_first(entry['rf'], model_dict), rf_glm, rtol=1e-6)


@pytest.mark.parametrize('dims', [(5,), (5, 4, 6)])
def test_to_entry_single_color_keeps_layout(dims):
    rf_glm = np.arange(np.prod(dims), dtype=np.float64).reshape(dims)
    entry = RfGlmTemplate._to_entry(rf_glm, dict(), dict(n_colors=1), sta_params=dict(dims=dims))
    assert entry['rf'].dtype == np.float32
    np.testing.assert_array_equal(entry['rf'], rf_glm)
    assert _rf_to_channels_first(entry['rf'], dict(n_colors=1)) is entry['rf']
    assert _rf_to_channels_first(entry['rf'], dict()) is entry['rf']


def test_to_entry_rejects_wrong_shape():
    with pytest.raises(AssertionError):
        RfGlmTemplate._to_entry(np.zeros((5, 4, 6)), dict(), dict(n_colors=1), sta_params=dict(dims=(5, 6, 4)))


# _MemmappedArrays
def test_memmapped_arrays_are_read_only_copies_and_deleted_on_gc():
    rng = np.random.default_rng(1)
    arrays = {(3, 2): dict(ch0=rng.normal(size=(7, 4)), ch1=rng.normal(size=(7, 4)).astype(np.float32)),
              (4, 2): dict(stimulus=np.arange(6).reshape(3, 2))}

    obj = _MemmappedArrays.from_arrays(arrays, prefix='djimaging_test_')

    assert list(obj) == list(arrays)
    files = []
    for k1, arrays_k1 in arrays.items():
        assert list(obj[k1]) == list(arrays_k1)
        for k2, array in arrays_k1.items():
            mm = obj[k1][k2]
            assert isinstance(mm, np.memmap) and mm.dtype == array.dtype and not mm.flags.writeable
            np.testing.assert_array_equal(mm, array)
            files.append(mm.filename)
    folder = os.path.dirname(files[0])
    assert os.path.basename(folder).startswith('djimaging_test_') and len(set(files)) == 3

    del mm, obj  # views must be released first, as when `sta_params` is dropped after `populate`
    gc.collect()
    assert not os.path.exists(folder)


def test_memmapped_arrays_survive_pickling_to_workers():
    """Copies in worker processes must neither delete the files nor keep them alive."""
    import pickle

    obj = _MemmappedArrays.from_arrays({1: dict(a=np.arange(5.))})
    folder = os.path.dirname(obj[1]['a'].filename)
    copy = pickle.loads(pickle.dumps(obj))
    np.testing.assert_array_equal(copy[1]['a'], np.arange(5.))
    del copy
    gc.collect()
    assert os.path.exists(folder)
    np.testing.assert_array_equal(obj[1]['a'], np.arange(5.))


def test_memmapped_arrays_delete_only_their_own_files():
    """Cleanup removes only the files it wrote; a foreign file keeps the folder (no recursive delete)."""
    obj = _MemmappedArrays.from_arrays({1: dict(a=np.arange(5.))})
    folder = os.path.dirname(obj[1]['a'].filename)
    foreign = os.path.join(folder, 'foreign.txt')
    with open(foreign, 'w') as f:
        f.write('keep')
    del obj
    gc.collect()
    try:
        assert os.listdir(folder) == ['foreign.txt']
    finally:
        os.remove(foreign)
        os.rmdir(folder)


# RfGlmParams
def test_other_params_dict_default_is_updated_not_replaced():
    default = RfGlmParamsTemplate.get_other_params_dict_default()
    assert default['frac_test'] == 0 and default['seed'] == 42

    updated = RfGlmParamsTemplate.get_other_params_dict_default(dict(frac_test=0.2, new_param=3))
    assert updated['frac_test'] == 0.2 and updated['new_param'] == 3
    assert {k: v for k, v in updated.items() if k not in ('frac_test', 'new_param')} == \
        {k: v for k, v in default.items() if k != 'frac_test'}


def _fake_glm_params(stim_row):
    """RfGlmParams instance (needed for `super()`) with a fake stimulus table that records inserts."""
    inserted = []

    class Params(RfGlmParamsTemplate):
        stimulus_table = FakeRel(row=dict(stim_name='noise', **stim_row))
        presentation_table = FakeRel(rows=[])
        primary_key = ['stim_name', 'dnoise_params_id']

        def __and__(self, restriction):
            return FakeRel(rows=[])

        def insert1(self, row, **kwargs):
            inserted.append(dict(row))

    table = object.__new__(Params)
    return table, inserted


def test_add_default_inserts_glm_params():
    stim = np.random.default_rng(2).integers(0, 2, size=(60, 2, 3)).astype(float)
    table, inserted = _fake_glm_params(dict(stim_trace=stim, stim_dict=dict(ntrigger_tot=50), ntrigger_rep=1,
                                            isrepeated=0, framerate=1 / FRAME_DT))

    table.add_default(fupsample_stim=1, filter_dur_s_past=0.3, filter_dur_s_future=0.1, df_ts=[4, 3], df_ws=[2],
                      betas=np.array([0.1]), kfold=2, metric='corrcoef', other_params_dict=dict(frac_test=0.25),
                      verbose=False)

    (row,) = inserted
    assert row['df_ts'] == (4, 3) and row['df_ws'] == (2,) and row['betas'] == (0.1,)
    assert row['kfold'] == 2 and row['metric'] == 'corrcoef' and row['output_nonlinearity'] == 'none'
    assert row['other_params_dict'] == RfGlmParamsTemplate.get_other_params_dict_default(dict(frac_test=0.25))
    assert row['whiten'] == 0
    assert row['dims'] == (4, 2, 3) and row['x_stimulus'].shape == (50, 4 * 6)


# RfGlm: parameters
def _stim_params(stim, filter_dur_s_past=0.4, filter_dur_s_future=0.):
    triggertimes = 1. + np.arange(stim.shape[0]) * FRAME_DT
    x_stimulus, rf_time, dims, burn_in, shift, dt, _ = FastStaParamsTemplate.prepare_stimulus(
        stim=stim, triggertimes=triggertimes, nframes_per_trigger=1, fupsample_stim=1,
        filter_dur_s_past=filter_dur_s_past, filter_dur_s_future=filter_dur_s_future)
    return dict(x_stimulus=x_stimulus, rf_time=rf_time, dims=dims, burn_in=burn_in, shift=shift, dt=dt)


def _glm_row(stim_params, df_ts=(4,), df_ws=(3,), betas=(0.01,), kfold=1, metric='mse', **other):
    other_params_dict = RfGlmParamsTemplate.get_other_params_dict_default(
        dict(dict(min_iters=10, max_iters=60, init_method='mle'), **other))
    return dict(
        stim_params, fupsample_stim=1, fupsample_trace=1, fit_kind='trace', lowpass_cutoff=0., pre_blur_sigma_s=0.,
        post_blur_sigma_s=0., whiten=0, whiten_reg=1e-3, df_ts=df_ts, df_ws=df_ws, betas=betas, kfold=kfold,
        metric=metric, output_nonlinearity='none', other_params_dict=other_params_dict)


def _glm_table(params_row=None, glm_device='cpu', glm_gpu_dtype='float32'):
    """RfGlm instance (needed for `super()`) with fake params table and key source."""
    class Table(RfGlmTemplate):
        params_table = FakeRel(row=params_row, stimulus_table=FakeRel(row=dict(stim_dict=dict())))
        key_source = FakeRel()

    table = object.__new__(Table)
    table.glm_device = glm_device
    table.glm_gpu_dtype = glm_gpu_dtype
    return table


def _binary_stim(shape, seed=3):
    return np.random.default_rng(seed).choice([-1., 1.], size=shape)


@needs_rfest
def test_prepare_sta_params_adds_glm_params_and_memmapped_projections():
    stim_params = _stim_params(_binary_stim((80, 4, 5)))
    # Candidate dfs larger than the RF are dropped (with a warning) once here, not for every trace.
    row = _glm_row(stim_params, df_ts=(3, 99), df_ws=(4, 99), betas=(0.1, 0.01), kfold=2)
    table = _glm_table(row)

    with pytest.warns(UserWarning):
        sta_params = table.prepare_sta_params()

    glm_params = sta_params['glm_params']
    assert glm_params['df_ts'] == (3,) and glm_params['df_ws'] == (4,)
    assert all(type(df) is int for df in glm_params['df_ts'] + glm_params['df_ws'])
    assert glm_params['kfold'] == 2 and glm_params['betas'] == (0.1, 0.01)
    assert glm_params['other_params_dict'] == row['other_params_dict']

    kwargs = RfGlmTemplate._get_glm_kwargs(sta_params)
    assert kwargs['dims'] == stim_params['dims'] and kwargs['min_iters'] == 10 and kwargs['df_ws'] == (4,)
    expected = ReceptiveFieldGLM(x_stimulus=sta_params['x_stimulus'], trace=None, **kwargs).compute_basis_projections()
    projections = sta_params['basis_projections']
    assert isinstance(projections, _MemmappedArrays) and set(projections) == set(expected)
    for df, xs_df in expected.items():
        for name, xs in xs_df.items():
            assert isinstance(projections[df][name], np.memmap)
            np.testing.assert_allclose(projections[df][name], xs)


@needs_rfest
def test_prepare_sta_params_1d_stimulus_has_no_spatial_dfs():
    stim_params = _stim_params(_binary_stim((60, 2)))
    table = _glm_table(_glm_row(stim_params, df_ws=()))
    sta_params = table.prepare_sta_params()
    assert sta_params['glm_params']['df_ws'] == ()
    assert set(sta_params['basis_projections']) == {(4,)}
    assert list(sta_params['basis_projections'][(4,)]) == ['ch0', 'ch1']


# RfGlm: fitting all traces of a presentation
def _true_rf(dims, lag, y, x, color):
    rf = np.zeros(dims)
    rf[(lag, y, x, color)[:len(dims)]] = 1.
    return rf


@pytest.mark.parametrize('use_projections', [True, False])
def test_compute_entries_recovers_rf_layout_and_skips_nonfinite_traces(use_projections, capsys):
    """Fit tiny GLMs on the CPU: the stored RF must peak at the lag, pixel and color of the true filter."""
    pytest.importorskip('rfest')
    stim = _binary_stim((400, 3, 4, 2))
    stim_params = _stim_params(stim)
    dims = stim_params['dims']
    row = _glm_row(stim_params, df_ts=(dims[0],), df_ws=(4,), betas=(0.001,), verbose=1)
    table = _glm_table(row)
    sta_params = table.prepare_sta_params()
    if not use_projections:
        sta_params.pop('basis_projections')

    x = stim_params['x_stimulus']
    true_rfs = [_true_rf(dims, 1, 2, 3, 1), _true_rf(dims, 2, 0, 1, 0)]
    rng = np.random.default_rng(4)
    traces = [x @ rf.ravel() + 0.1 * rng.normal(size=x.shape[0]) for rf in true_rfs]
    traces = [traces[0][:-7], np.full(x.shape[0], np.nan), traces[1]]  # traces may be shorter than the stimulus

    entries = table._compute_entries(traces, sta_params, n_jobs=1)

    assert entries[1] is None and 'Skipping trace' in capsys.readouterr().out
    for entry, true_rf in zip([entries[0], entries[2]], true_rfs):
        assert entry['rf'].shape == dims and entry['rf'].dtype == np.float32
        peak = np.unravel_index(np.argmax(np.abs(entry['rf'])), dims)
        assert peak == np.unravel_index(np.argmax(true_rf), dims)
        assert entry['model_dict']['n_colors'] == 2 and entry['quality_dict']['corrcoef_train'] > 0.9
    assert entries[0]['model_dict']['y_train'].size == traces[0].size - stim_params['burn_in']


def _stub_fit(trace, glm_kwargs, basis_projections=None, x_stimulus=None, single_threaded=False):
    """Stand-in for `fit_receptive_field_glm` (module level, so that worker processes can unpickle it)."""
    dims = glm_kwargs['dims']
    rf = np.full(dims, float(trace[0]))
    info = dict(n=trace.size, single_threaded=single_threaded, has_projections=basis_projections is not None,
                x_rows=None if x_stimulus is None else x_stimulus.shape[0])
    return rf, dict(corrcoef_train=float(trace[0])), dict(n_colors=1, **info)


def _stub_sta_params(n_rows=20, with_projections=True):
    sta_params = dict(dt=0.1, dims=(3, 2), rf_time=np.arange(3), shift=0, burn_in=2, x_stimulus=np.zeros((n_rows, 6)),
                      glm_params=dict(df_ts=(3,), df_ws=(), betas=(0.1,), kfold=1, metric='mse',
                                      output_nonlinearity='none', other_params_dict=dict()))
    if with_projections:
        sta_params['basis_projections'] = {(3,): dict(stimulus=np.zeros((n_rows, 3)))}
    return sta_params


@pytest.mark.parametrize('n_jobs', [1, 2])
@pytest.mark.parametrize('with_projections', [True, False])
def test_compute_entries_cpu_dispatch(monkeypatch, n_jobs, with_projections):
    monkeypatch.setattr(glm, 'fit_receptive_field_glm', _stub_fit)
    table = _glm_table(glm_device='auto')
    monkeypatch.setattr('djimaging.utils.receptive_fields.rfest_glm.gpu_available', lambda: False)
    traces = [np.full(15, 1.), np.array([2., np.inf]), np.full(20, 3.)]

    sta_params = _stub_sta_params(with_projections=with_projections)
    if with_projections:  # as from `prepare_sta_params`
        sta_params['basis_projections'] = _MemmappedArrays.from_arrays(sta_params['basis_projections'])

    entries = table._compute_entries(traces, sta_params, n_jobs=n_jobs)

    assert entries[1] is None
    for entry, value, n in [(entries[0], 1., 15), (entries[2], 3., 20)]:
        np.testing.assert_array_equal(entry['rf'], np.full((3, 2), value, dtype=np.float32))
        md = entry['model_dict']
        assert md['n'] == n and md['single_threaded'] == (n_jobs > 1)
        assert md['has_projections'] == with_projections
        assert md['x_rows'] == (None if with_projections else n)
    if with_projections:
        np.testing.assert_array_equal(sta_params['basis_projections'][(3,)]['stimulus'], np.zeros((20, 3)))


@pytest.mark.parametrize('glm_device', ['cpu', 'auto'])
def test_compute_entries_without_finite_traces(monkeypatch, glm_device):
    monkeypatch.setattr('djimaging.utils.receptive_fields.rfest_glm.gpu_available', lambda: False)
    table = _glm_table(glm_device=glm_device)
    assert table._compute_entries([np.full(5, np.nan)], _stub_sta_params(), n_jobs=4) == [None]
    assert table._compute_entries([], _stub_sta_params(), n_jobs=4) == []


def test_compute_entries_gpu_fits_finite_traces_jointly(monkeypatch):
    calls = []

    def fake_fit_glms(traces, glm_kwargs, basis_projections, dtype=None):
        calls.append(dict(n=len(traces), basis_projections=basis_projections, dtype=dtype))
        return [_stub_fit(trace, glm_kwargs) for trace in traces]

    monkeypatch.setattr(glm, 'fit_receptive_field_glms', fake_fit_glms)
    monkeypatch.setattr('djimaging.utils.receptive_fields.rfest_glm.gpu_available', lambda: True)
    monkeypatch.setattr('djimaging.utils.receptive_fields.rfest_glm.basis_projections_to_device',
                        lambda bp, dtype: dict(device=bp, dtype=dtype))
    table = _glm_table(glm_device='gpu', glm_gpu_dtype='float32')
    sta_params = _stub_sta_params()

    entries = table._compute_entries([np.full(20, 5.), np.full(20, np.nan), np.full(20, 6.)], sta_params, n_jobs=1)

    assert entries[1] is None and [e['rf'][0, 0] for e in (entries[0], entries[2])] == [5., 6.]
    (call,) = calls
    assert call['n'] == 2 and call['dtype'] == 'float32'
    assert call['basis_projections']['device'] is sta_params['basis_projections']
    assert sta_params['_basis_projections_device_float32'] is call['basis_projections']


def test_use_gpu(monkeypatch):
    available = dict(value=False)
    monkeypatch.setattr('djimaging.utils.receptive_fields.rfest_glm.gpu_available', lambda: available['value'])

    assert not _glm_table(glm_device='cpu')._use_gpu()
    assert not _glm_table(glm_device='auto')._use_gpu()
    with pytest.raises(RuntimeError, match='jax finds no GPU'):
        _glm_table(glm_device='gpu')._use_gpu()
    with pytest.raises(ValueError, match="glm_device must be"):
        _glm_table(glm_device='GPU')._use_gpu()

    available['value'] = True
    assert _glm_table(glm_device='auto')._use_gpu() and _glm_table(glm_device='gpu')._use_gpu()
    assert not _glm_table(glm_device='cpu')._use_gpu()


@needs_rfest
def test_get_device_basis_projections_computes_and_caches(monkeypatch):
    copies = []

    def fake_to_device(bp, dtype):
        copies.append(dtype)
        return dict(device=bp, dtype=dtype)

    monkeypatch.setattr('djimaging.utils.receptive_fields.rfest_glm.basis_projections_to_device', fake_to_device)
    stim_params = _stim_params(_binary_stim((50, 2)))
    sta_params = dict(stim_params, glm_params=dict(
        df_ts=(3,), df_ws=(), betas=(0.1,), kfold=1, metric='mse', output_nonlinearity='none',
        other_params_dict=dict()))

    table = _glm_table(glm_gpu_dtype=np.float64)
    device_bp = table._get_device_basis_projections(sta_params)
    assert table._get_device_basis_projections(sta_params) is device_bp and copies == [np.float64]
    assert set(sta_params['basis_projections']) == {(3,)} and device_bp['device'] is sta_params['basis_projections']
    assert sta_params['_basis_projections_device_float64'] is device_bp

    table.glm_gpu_dtype = 'float32'
    assert table._get_device_basis_projections(sta_params)['dtype'] == 'float32' and len(copies) == 2


# RfGlm: plots
def test_plot1_summary_passes_channels_first_rf(monkeypatch):
    dims = (5, 3, 4, 2)
    rf = np.random.default_rng(5).normal(size=dims).astype(np.float32)
    model_dict = dict(n_colors=2)
    calls = []
    monkeypatch.setattr(glm, 'plot_rf_summary', lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(glm.plt, 'show', lambda: None)

    rel = FakeRel(row=dict(rf=rf, quality_dict=dict(q=1), model_dict=model_dict), primary_key=['roi_id', 'field'])
    table = make_fake(RfGlmTemplate, ['plot1'], primary_key=['roi_id', 'field'])
    table.__class__.__and__ = lambda self, key: rel
    table.plot1(key=dict(roi_id=3, field='GCL1', other=0))

    (call,) = calls
    np.testing.assert_array_equal(call['rf'], np.moveaxis(rf, -1, 0))
    assert call['quality_dict'] == dict(q=1) and call['model_dict'] is model_dict and call['title'] == '3 GCL1'


def test_plot1_other_kinds_use_fast_sta_plots():
    calls = []

    class Table(RfGlmTemplate):
        def plot1_frames(self, key=None, **kwargs):
            calls.append((key, kwargs))

    table = object.__new__(Table)
    table.plot1(key=dict(roi_id=1), kind='frames', downsample=2)
    assert calls == [(dict(roi_id=1), dict(downsample=2))]
    assert RfGlmTemplate.plot1.__defaults__ == (None, 'summary')
    assert FastStaTemplate.plot1.__defaults__ == (None, 'frames')


# RfGlmQualityDict
def test_quality_dict_make_fills_missing_metrics_with_nan():
    glm_table = FakeRel(row=dict(quality_dict=dict(corrcoef_train=0.8, mse_train=0.3, corrcoef_test=0.5,
                                                   score_permX=np.ones(3))))
    table = make_fake(RfGlmQualityDictTemplate, ['make'], glm_table=glm_table)
    table.make(dict(roi_id=1))
    (row,) = table.inserted
    assert row['roi_id'] == 1 and row['corrcoef_train'] == 0.8 and row['mse_train'] == 0.3
    assert row['corrcoef_test'] == 0.5
    assert all(np.isnan(row[k]) for k in ('corrcoef_dev', 'mse_dev', 'mse_test'))
    assert 'score_permX' not in row


def test_quality_dict_key_source_and_plot():
    glm_table = FakeRel(name='glm')
    table = make_fake(RfGlmQualityDictTemplate, ['key_source'], glm_table=glm_table)
    assert table.key_source is glm_table
    assert make_fake(RfGlmQualityDictTemplate, ['key_source'], glm_table=None).key_source is None

    class Rel:
        def __and__(self, restriction):
            self.restriction = restriction
            return self

        def to_pandas(self):
            return pd.DataFrame(dict(a=[1]))

    rel = Rel()
    table = make_fake(RfGlmQualityDictTemplate, ['plot'])
    table.__class__.__and__ = lambda self, restriction: rel & restriction
    df = table.plot(dict(roi_id=1), dict(field='GCL1'))
    assert isinstance(df, pd.DataFrame) and len(rel.restriction) == 2


# RfGlmQualityParams
def test_quality_params_add_default():
    table = make_fake(RfGlmQualityParamsTemplate, ['add_default'])
    table.add_default(max_mse=2.)
    assert table.inserted == [dict(glm_quality_params_id=1, min_corrcoef=0.1, max_mse=2., perm_alpha=0.001)]


# RfGlmQuality
def _glm_quality(quality_dict, metric='mse', min_corrcoef=0.1, max_mse=1., perm_alpha=0.001):
    glm_table = FakeRel(row=dict(quality_dict=quality_dict, model_dict=dict(metric=metric)))
    params_table = FakeRel(row=dict(min_corrcoef=min_corrcoef, max_mse=max_mse, perm_alpha=perm_alpha))
    table = make_fake(RfGlmQualityTemplate, ['make'], glm_table=glm_table, params_table=params_table)
    table.make(dict(roi_id=1, glm_quality_params_id=1))
    (row,) = table.inserted
    assert row['roi_id'] == 1 and row['glm_quality_params_id'] == 1
    return row['rf_glm_qidx']


def test_glm_quality_train_only():
    good = dict(corrcoef_train=0.5, mse_train=0.5)
    assert _glm_quality(good) == 1.
    assert _glm_quality(dict(good, corrcoef_train=0.05)) == 0.5
    assert _glm_quality(dict(good, mse_train=1.5)) == 0.5
    assert _glm_quality(dict(corrcoef_train=np.nan, mse_train=np.nan)) == 0.
    # Only the criteria with a positive threshold count; the permutation test needs test data.
    assert _glm_quality(dict(good, corrcoef_train=0.05), max_mse=0) == 0.
    assert _glm_quality(dict(good, mse_train=1.5), min_corrcoef=0) == 0.


def test_glm_quality_test_and_dev_scores_must_pass_too():
    good = dict(corrcoef_train=0.5, mse_train=0.5, corrcoef_test=0.3, mse_test=0.8, corrcoef_dev=0.4, mse_dev=0.9)
    assert _glm_quality(good, perm_alpha=0) == 1.
    assert _glm_quality(dict(good, corrcoef_test=0.05), perm_alpha=0) == 0.5
    assert _glm_quality(dict(good, corrcoef_dev=0.05), perm_alpha=0) == 0.5
    assert _glm_quality(dict(good, mse_dev=1.1, mse_test=1.2), perm_alpha=0) == 0.5


@pytest.mark.parametrize('metric, score_test, passes', [
    ('mse', 0.2, True),  # much lower MSE than for permuted traces
    ('mse', 1.0, False),
    ('corrcoef', 0.6, True),  # much higher correlation than for permuted traces
    ('corrcoef', 0.0, False),
])
def test_glm_quality_permutation_test(metric, score_test, passes):
    rng = np.random.default_rng(6)
    score_permX = (1.0 if metric == 'mse' else 0.0) + 0.01 * rng.normal(size=20)
    quality_dict = dict(corrcoef_train=0.5, mse_train=0.5, corrcoef_test=0.5, mse_test=0.5,
                        score_test=score_test, score_permX=score_permX)
    assert _glm_quality(quality_dict, metric=metric) == pytest.approx((2 + passes) / 3)
    assert _glm_quality(quality_dict, metric=metric, min_corrcoef=0, max_mse=0) == float(passes)
    # Without perm_alpha, the permutation test is ignored.
    assert _glm_quality(quality_dict, metric=metric, perm_alpha=0) == 1.


def test_glm_quality_without_criterion_raises():
    with pytest.raises(ValueError, match='No quality criterion'):
        _glm_quality(dict(corrcoef_train=0.5, mse_train=0.5), min_corrcoef=0, max_mse=0, perm_alpha=0.001)


def test_glm_quality_key_source_and_plot(monkeypatch):
    class Rel(FakeRel):
        def __mul__(self, other):
            return ('product', self, other)

    glm_table, params_table = Rel(), Rel()
    table = make_fake(RfGlmQualityTemplate, ['key_source', 'plot'], glm_table=glm_table, params_table=params_table)
    assert table.key_source == ('product', glm_table, params_table)
    assert make_fake(RfGlmQualityTemplate, ['key_source'], glm_table=None, params_table=None).key_source is None

    shown = []
    monkeypatch.setattr(glm.plt, 'show', lambda: shown.append(glm.plt.gca().get_title()))
    rel = FakeRel(rows=[dict(rf_glm_qidx=q) for q in (0., 0.5, 1.)])
    table.__class__.__and__ = lambda self, restriction: rel
    table.plot(glm_quality_params_id=2)
    glm.plt.close('all')
    assert shown == ['glm_quality_params_id=2']
