"""Cascade spike estimation helpers: dF/F proxy, trace preprocessing, add_default, make/key_source/populate on fakes."""
import sys
import types

import datajoint as dj
import numpy as np
import pytest

from djimaging.tables.spike_estimation import cascade as cascade_mod
from djimaging.tables.spike_estimation.cascade import (
    CascadeParamsTemplate, CascadeSpikesTemplate, CascadeTracesParamsTemplate, CascadeTracesTemplate,
    compute_cascade_firing_rate, compute_dff)
from tests.tables._fake_dj import FakeRel, make_fake


class _RelMeta(type):
    """Like DataJoint's TableMeta: ``&`` and ``*`` work on the class, ``proj`` only on instances."""

    def __and__(cls, other):
        return cls() & other

    def __mul__(cls, other):
        return cls() * other


class _Product:
    def __init__(self, *parts):
        self.parts = parts

    def __mul__(self, other):
        return _Product(*self.parts, other)


class ClassRel(FakeRel, metaclass=_RelMeta):
    """A table *class* (as bound in a schema) whose instances behave like FakeRel."""
    _rows = [{}]

    def __init__(self):
        super().__init__(rows=self._rows)

    def __mul__(self, other):
        return _Product(self, other)


def class_rel(rows):
    return type('BoundTable', (ClassRel,), {'_rows': rows})


# ---------------------------------------------------------------- compute_dff

def test_compute_dff_maps_percentiles_to_zero_and_one():
    trace = np.linspace(-3., 7., 1001)
    dff = compute_dff(trace, q_lower=10, q_upper=90)
    assert np.percentile(dff, 10) == pytest.approx(0.)
    assert np.percentile(dff, 90) == pytest.approx(1.)
    # affine map: shape unchanged
    np.testing.assert_allclose(np.diff(dff), np.diff(dff)[0])


def test_compute_dff_default_percentiles():
    trace = np.arange(201.)
    dff = compute_dff(trace)
    lo, hi = np.percentile(trace, 2.5), np.percentile(trace, 80)
    np.testing.assert_allclose(dff, (trace - lo) / (hi - lo))


def test_compute_dff_does_not_modify_input_and_accepts_list_and_int():
    trace = np.arange(10)
    trace_copy = trace.copy()
    dff = compute_dff(trace)
    np.testing.assert_array_equal(trace, trace_copy)
    assert np.issubdtype(dff.dtype, np.floating)
    np.testing.assert_allclose(compute_dff(list(trace)), dff)


def test_compute_dff_constant_trace_is_zero():
    np.testing.assert_allclose(compute_dff(np.full(20, 4.)), 0.)


def test_compute_dff_nan_propagates():
    dff = compute_dff(np.array([1., 2., np.nan, 4.]))
    assert dff.shape == (4,)
    assert np.isnan(dff).any()


# ---------------------------------------------------------------- compute_cascade_firing_rate

def _drifting_trace(n=2000, dt=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    events = np.zeros(n)
    events[rng.choice(n, 20, replace=False)] = 5.
    kernel = np.exp(-np.arange(40) * dt / 0.3)
    signal = np.convolve(events, kernel)[:n]
    drift = 50. + 0.2 * t
    return t, drift + signal, signal


def test_compute_cascade_firing_rate_removes_drift_and_normalizes():
    t, trace, signal = _drifting_trace()
    trace_in = trace.copy()
    out = compute_cascade_firing_rate(trace, trace_dt=0.05, window_len_seconds=20, poly_order=3)
    np.testing.assert_array_equal(trace, trace_in)
    assert out.shape == trace.shape
    assert np.percentile(out, 2.5) == pytest.approx(0., abs=1e-9)
    assert np.percentile(out, 80) == pytest.approx(1., abs=1e-9)
    # linear drift is gone: no trend in the output
    slope = np.polyfit(t, out, 1)[0]
    assert abs(slope * t[-1]) < 0.1 * np.ptp(out)
    # the events are still there
    assert np.corrcoef(out, signal)[0, 1] > 0.9


def test_compute_cascade_firing_rate_suppresses_edge_artifact():
    _, trace, _ = _drifting_trace()
    clean = compute_cascade_firing_rate(trace, 0.05, 20, 3)
    trace_art = trace.copy()
    trace_art[0] = 1e4
    out = compute_cascade_firing_rate(trace_art, 0.05, 20, 3)
    assert np.max(np.abs(out)) < 10 * np.max(np.abs(clean))


def test_compute_cascade_firing_rate_f_cutoff_zero_or_none_is_no_filter():
    _, trace, _ = _drifting_trace()
    a = compute_cascade_firing_rate(trace, 0.05, 20, 3, f_cutoff=None)
    b = compute_cascade_firing_rate(trace, 0.05, 20, 3, f_cutoff=0)
    np.testing.assert_array_equal(a, b)


def test_compute_cascade_firing_rate_lowpass_reduces_noise():
    rng = np.random.default_rng(1)
    _, trace, _ = _drifting_trace()
    noisy = trace + rng.normal(0, 1., trace.size)
    raw = compute_cascade_firing_rate(noisy, 0.05, 20, 3)
    filt = compute_cascade_firing_rate(noisy, 0.05, 20, 3, f_cutoff=1.)
    assert np.std(np.diff(filt)) < 0.5 * np.std(np.diff(raw))


def test_compute_cascade_firing_rate_int_trace():
    _, trace, _ = _drifting_trace()
    out = compute_cascade_firing_rate(np.round(trace * 10).astype(int), 0.05, 20, 3)
    assert np.issubdtype(out.dtype, np.floating)
    assert np.all(np.isfinite(out))


# ---------------------------------------------------------------- add_default

def test_traces_params_add_default_one_row_per_stimulus():
    table = make_fake(CascadeTracesParamsTemplate, ['add_default'],
                      stimulus_table=FakeRel(rows=[dict(stim_name='chirp'), dict(stim_name='noise')]))
    table.add_default(poly_order=3.0)
    assert [r['stim_name'] for r in table.inserted] == ['chirp', 'noise']
    row = table.inserted[0]
    assert row['f_cutoff'] == 0 and row['fs_resample'] == 0
    assert isinstance(row['poly_order'], int)
    assert row['window_length'] == 60 and row['cas_params_id'] == 1


def test_traces_params_add_default_explicit_values():
    table = make_fake(CascadeTracesParamsTemplate, ['add_default'], stimulus_table=FakeRel())
    table.add_default(stim_names=['chirp'], f_cutoff=2.5, fs_resample=10, q_lower=5, q_upper=95)
    assert table.inserted == [dict(cas_params_id=1, window_length=60, poly_order=3, q_lower=5, q_upper=95,
                                   fs_resample=10, f_cutoff=2.5, stim_name='chirp')]


@pytest.mark.parametrize('q_lower, q_upper', [(80, 80), (90, 10), (-1, 50), (10, 101)])
def test_traces_params_add_default_rejects_bad_percentiles(q_lower, q_upper):
    table = make_fake(CascadeTracesParamsTemplate, ['add_default'], stimulus_table=FakeRel())
    with pytest.raises(AssertionError):
        table.add_default(stim_names=['chirp'], q_lower=q_lower, q_upper=q_upper)
    assert table.inserted == []


def test_cascade_params_add_default():
    table = make_fake(CascadeParamsTemplate, ['add_default'])
    table.add_default('Global_EXC_7.5Hz_smoothing200ms', cascade_folder='/cascade', cascade_params_id=2)
    assert table.inserted == [dict(cascade_params_id=2, model_name='Global_EXC_7.5Hz_smoothing200ms',
                                   cascade_folder='/cascade', cascade_model_subfolder='Pretrained_models')]


# ---------------------------------------------------------------- CascadeTraces.make

def _traces_table(trace, trace_t0=1.0, triggertimes=(2.0, 3.0), fs_resample=0.):
    return make_fake(
        CascadeTracesTemplate, ['make'],
        cascadetraces_params_table=FakeRel(dict(window_length=20, poly_order=3, q_lower=2.5, q_upper=80.,
                                                f_cutoff=0., fs_resample=fs_resample)),
        traces_table=FakeRel(dict(trace_t0=trace_t0, trace_dt=0.05, trace=trace)),
        presentation_table=FakeRel(dict(triggertimes=np.array(triggertimes))))


def test_cascade_traces_make_inserts_preprocessed_trace():
    _, trace, _ = _drifting_trace()
    table = _traces_table(trace)
    table.make(dict(roi_id=3))
    row = table.inserted[0]
    assert row['roi_id'] == 3 and row['pp_trace_t0'] == 1.0 and row['pp_trace_dt'] == 0.05
    assert row['pp_trace'].dtype == np.float32
    np.testing.assert_allclose(row['pp_trace'], compute_cascade_firing_rate(trace, 0.05, 20, 3), rtol=1e-5,
                               atol=1e-6)


def test_cascade_traces_make_rejects_stimulus_before_trace():
    _, trace, _ = _drifting_trace()
    table = _traces_table(trace, trace_t0=5.0, triggertimes=(2.0, 3.0))
    with pytest.raises(ValueError, match='stim_start'):
        table.make(dict(roi_id=1))
    assert table.inserted == []


def test_cascade_traces_make_warns_on_resample():
    _, trace, _ = _drifting_trace()
    table = _traces_table(trace, fs_resample=10.)
    with pytest.warns(UserWarning, match='fs_resample'):
        table.make(dict(roi_id=1))


# ---------------------------------------------------------------- CascadeSpikes.make

class _FakeCascade:
    def __init__(self):
        self.calls = []

    def predict(self, model_name, traces, verbosity=0, model_folder=None):
        self.calls.append(dict(model_name=model_name, traces=np.array(traces), model_folder=model_folder))
        return np.asarray(traces, dtype=np.float64) * 2.


class _InsertManyRecorder:
    def __init__(self):
        self.inserted = []

    def insert(self, rows, **kwargs):
        self.inserted.extend(dict(r) for r in rows)


def _spikes_table(pp_traces, roi_ids):
    namespace = {'make': CascadeSpikesTemplate.make}
    table = type('FakeSpikes', (_InsertManyRecorder,), namespace)()
    table.cascadetraces_table = FakeRel(rows=[dict(pp_trace=p, roi_id=r) for p, r in zip(pp_traces, roi_ids)])
    table.cascade_params_table = FakeRel(dict(model_name='model'))
    return table


@pytest.mark.parametrize('n_rois', [1, 3])
def test_cascade_spikes_make_one_row_per_roi(n_rois):
    pp_traces = [np.arange(50, dtype=np.float32) + i for i in range(n_rois)]
    roi_ids = list(range(10, 10 + n_rois))
    table = _spikes_table(pp_traces, roi_ids)
    fake_cascade = _FakeCascade()
    table.make(dict(field='f'), cascade_models_path='/models', cascade=fake_cascade)
    assert fake_cascade.calls[0]['traces'].shape == (n_rois, 50)
    assert fake_cascade.calls[0]['model_name'] == 'model'
    assert fake_cascade.calls[0]['model_folder'] == '/models'
    assert [r['roi_id'] for r in table.inserted] == roi_ids
    for row, pp in zip(table.inserted, pp_traces):
        assert row['field'] == 'f'
        assert row['spike_prob'].dtype == np.float32
        np.testing.assert_allclose(row['spike_prob'], 2 * pp)


def test_cascade_spikes_make_no_traces_inserts_nothing():
    table = _spikes_table([], [])
    fake_cascade = _FakeCascade()
    table.make(dict(field='f'), cascade_models_path='/models', cascade=fake_cascade)
    assert fake_cascade.calls == [] and table.inserted == []


# ---------------------------------------------------------------- key_source with schema-bound table classes

def test_cascade_traces_key_source_with_bound_classes():
    table = make_fake(CascadeTracesTemplate, [], traces_table=class_rel([{}]),
                      cascadetraces_params_table=class_rel([{}]))
    assert isinstance(vars(CascadeTracesTemplate)['key_source'].fget(table), _Product)


def test_cascade_spikes_key_source_one_job_per_presentation_incl_extra_trace_keys(monkeypatch):
    """All primary attributes of CascadeTraces except roi_id (e.g. motion_params_id in motion mode) are in the key."""
    calls = []

    class FakeU:
        def __init__(self, *attrs):
            calls.append(attrs)

        def __and__(self, other):
            return self

        def __mul__(self, other):
            return ('key_source', other)

    monkeypatch.setattr(cascade_mod.dj, 'U', FakeU)
    traces_cls = type('BoundTraces', (ClassRel,), {'primary_key': [
        'field', 'stim_name', 'motion_params_id', 'roi_id', 'cas_params_id']})
    table = make_fake(CascadeSpikesTemplate, [], cascadetraces_table=traces_cls,
                      cascade_params_table=class_rel([{}]))
    key_source = vars(CascadeSpikesTemplate)['key_source'].fget(table)
    assert key_source[0] == 'key_source'
    assert calls == [('field', 'stim_name', 'motion_params_id', 'cas_params_id')]


def test_cascade_spikes_key_source_unbound_is_none():
    table = make_fake(CascadeSpikesTemplate, [], cascadetraces_table=None, cascade_params_table=None)
    assert vars(CascadeSpikesTemplate)['key_source'].fget(table) is None


# ---------------------------------------------------------------- CascadeSpikes.populate

def test_cascade_spikes_populate_rejects_reserved_make_kwargs():
    class Spikes(CascadeSpikesTemplate):
        cascade_params_table = class_rel([{}])

    with pytest.raises(ValueError, match='cascade'):
        Spikes().populate(make_kwargs=dict(cascade=None))


def test_cascade_spikes_populate_passes_cascade_per_params_id(tmp_path, monkeypatch):
    folder = tmp_path / 'Cascade'
    folder.mkdir()
    rows = [dict(cascade_params_id=1, cascade_folder=str(folder), cascade_model_subfolder='Pretrained_models'),
            dict(cascade_params_id=2, cascade_folder=str(folder), cascade_model_subfolder='Other')]

    class Spikes(CascadeSpikesTemplate):
        cascade_params_table = class_rel(rows)

    fake_cascade = types.SimpleNamespace(predict=None)
    checked = []
    fake_pkg = types.ModuleType('cascade2p')
    fake_pkg.checks = types.SimpleNamespace(check_packages=lambda: checked.append(True))
    fake_pkg.cascade = fake_cascade
    monkeypatch.setitem(sys.modules, 'cascade2p', fake_pkg)
    monkeypatch.setattr(sys, 'path', list(sys.path))

    calls = []
    monkeypatch.setattr(dj.Computed, 'populate',
                        lambda self, *restr, make_kwargs=None, **kw: calls.append((restr, make_kwargs)),
                        raising=False)

    Spikes().populate(make_kwargs=dict(verboselvl=1))

    assert str(folder) in sys.path
    assert checked == [True]  # imported once for the shared folder
    assert [c[0] for c in calls] == [({'cascade_params_id': 1},), ({'cascade_params_id': 2},)]
    assert all(c[1]['cascade'] is fake_cascade and c[1]['verboselvl'] == 1 for c in calls)
    assert calls[1][1]['cascade_models_path'] == str(folder / 'Other')


def test_module_imports_no_cascade_package():
    # the optional cascade2p package is only imported inside populate
    assert not hasattr(cascade_mod, 'cascade2p')


# ---------------------------------------------------------------- Cascade provenance (commit, issue #90 check)

_OLD_UTILS = '''
def preprocess_traces(traces, before_frac, window_size):
    start = int(before_frac * window_size -1)
    return start
'''
_NEW_UTILS = _OLD_UTILS.replace(' -1)', ')')


def _install_fake_cascade_utils(tmp_path, monkeypatch, source):
    pkg = tmp_path / 'pkg' / 'cascade2p'
    pkg.mkdir(parents=True)
    (pkg / '__init__.py').write_text('')
    (pkg / 'utils.py').write_text(source)
    monkeypatch.setattr(sys, 'path', [str(tmp_path / 'pkg')] + list(sys.path))
    for name in ('cascade2p', 'cascade2p.utils'):
        monkeypatch.delitem(sys.modules, name, raising=False)


@pytest.mark.parametrize('source, expected', [(_OLD_UTILS, True), (_NEW_UTILS, False)])
def test_cascade_has_off_by_one_bug(tmp_path, monkeypatch, source, expected):
    _install_fake_cascade_utils(tmp_path, monkeypatch, source)
    assert cascade_mod.cascade_has_off_by_one_bug() is expected


def test_cascade_has_off_by_one_bug_unknown_without_package(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cascade2p', types.ModuleType('cascade2p'))
    monkeypatch.delitem(sys.modules, 'cascade2p.utils', raising=False)
    assert cascade_mod.cascade_has_off_by_one_bug() is None


def test_get_cascade_commit(tmp_path):
    import subprocess
    repo = tmp_path / 'Cascade'
    repo.mkdir()
    git = ['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'commit.gpgsign=false']
    try:
        subprocess.run(git + ['init', '-q'], check=True)
        subprocess.run(git + ['commit', '-q', '--allow-empty', '-m', 'x'], check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip('git not available')
    head = subprocess.run(git + ['rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    assert cascade_mod.get_cascade_commit(repo) == head


def test_get_cascade_commit_missing_folder(tmp_path):
    assert cascade_mod.get_cascade_commit(tmp_path / 'does_not_exist') is None


def test_cascade_spikes_make_stores_commit():
    table = _spikes_table([np.zeros(5, dtype=np.float32)], [1])
    table.make(dict(field='f'), cascade_models_path='/m', cascade=_FakeCascade(), cascade_commit='a' * 40)
    assert table.inserted[0]['cascade_commit'] == 'a' * 40
    table = _spikes_table([np.zeros(5, dtype=np.float32)], [1])
    table.make(dict(field='f'), cascade_models_path='/m', cascade=_FakeCascade())
    assert table.inserted[0]['cascade_commit'] == ''


@pytest.mark.parametrize('source, warns', [(_OLD_UTILS, True), (_NEW_UTILS, False)])
def test_cascade_spikes_populate_warns_and_passes_commit(tmp_path, monkeypatch, source, warns):
    import warnings
    _install_fake_cascade_utils(tmp_path, monkeypatch, source)
    pkg = sys.modules.setdefault('cascade2p', __import__('cascade2p'))
    monkeypatch.setattr(pkg, 'checks', types.SimpleNamespace(check_packages=lambda: None), raising=False)
    monkeypatch.setattr(pkg, 'cascade', types.SimpleNamespace(predict=None), raising=False)
    monkeypatch.setattr(cascade_mod, 'get_cascade_commit', lambda folder: 'b' * 40)
    folder = tmp_path / 'Cascade'
    folder.mkdir()

    class Spikes(CascadeSpikesTemplate):
        cascade_params_table = class_rel([dict(cascade_params_id=1, cascade_folder=str(folder),
                                               cascade_model_subfolder='Pretrained_models')])

    calls = []
    monkeypatch.setattr(dj.Computed, 'populate',
                        lambda self, *restr, make_kwargs=None, **kw: calls.append(make_kwargs), raising=False)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        Spikes().populate()
    assert any('issue #90' in str(w.message) for w in rec) is warns
    assert calls[0]['cascade_commit'] == 'b' * 40
    with pytest.raises(ValueError, match='cascade_commit'):
        Spikes().populate(make_kwargs=dict(cascade_commit='x'))
