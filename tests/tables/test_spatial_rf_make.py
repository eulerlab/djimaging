"""FitGauss2DRFTemplate / FitDoG2DRFTemplate on synthetic spatial RFs (fake relations, no database)."""
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

from djimaging.tables.receptivefield import spatial_rf
from djimaging.tables.receptivefield.spatial_rf import FitDoG2DRFTemplate, FitGauss2DRFTemplate
from tests.tables._fake_dj import FakeRel, make_fake

PIX_X_UM, PIX_Y_UM = 30., 20.
SHAPE = (20, 30)


def _gauss(x0, y0, sx, sy, amp=1., shape=SHAPE):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return amp * np.exp(-0.5 * (((xx - x0) / sx) ** 2 + ((yy - y0) / sy) ** 2))


def _dog(amp=1., x0=12.3, y0=8.7):
    return _gauss(x0, y0, 2., 3., amp) - _gauss(x0, y0, 6., 9., 0.2 * amp)


def _table(cls, srf, polarity=None, methods=('make',), **attrs):
    return make_fake(cls, list(methods), _polarity=polarity,
                     split_rf_table=FakeRel(dict(srf=srf)),
                     stimulus_table=FakeRel(dict(stim_dict=dict(pix_scale_x_um=PIX_X_UM, pix_scale_y_um=PIX_Y_UM))),
                     **attrs)


def _make(table, key=None, **kwargs):
    key = dict(roi_id=1) if key is None else key
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        table.make(key, **kwargs)
    return [str(wi.message) for wi in w]


def _expected_area(sx, sy):
    return np.pi * (2 * sx * PIX_X_UM) * (2 * sy * PIX_Y_UM)


@pytest.mark.parametrize('cls', [FitGauss2DRFTemplate, FitDoG2DRFTemplate])
def test_key_source_is_projection_of_split_rf_table(cls):
    split_rf_table = FakeRel(dict(srf=np.zeros(3)))
    table = make_fake(cls, [], split_rf_table=split_rf_table)
    key_source = vars(cls)['key_source'].fget
    assert key_source(table) is split_rf_table
    # Unbound upstream table: no key source instead of an error.
    assert key_source(make_fake(cls, [], split_rf_table=None)) is None


@pytest.mark.parametrize('cls', [FitGauss2DRFTemplate, FitDoG2DRFTemplate])
def test_definition_references_split_rf_table(cls):
    definition = vars(cls)['definition'].fget(None)
    assert '-> self.split_rf_table' in definition
    for attr in ['srf_fit', 'srf_params', 'rf_area_um2', 'rf_cdia_um', 'center_index', 'surround_index', 'rf_qidx']:
        assert attr in definition


# --- Gauss ---

@pytest.mark.parametrize('amp', [1., -1., 0.5])
@pytest.mark.parametrize('polarity', [None, 'match'])
def test_gauss_make_recovers_parameters(amp, polarity):
    x0, y0, sx, sy = 12.3, 8.7, 2., 3.
    srf = _gauss(x0, y0, sx, sy, amp)
    table = _table(FitGauss2DRFTemplate, srf, polarity=int(np.sign(amp)) if polarity == 'match' else None)
    key = dict(roi_id=1)
    _make(table, key)
    assert key == dict(roi_id=1)

    entry, = table.inserted
    assert entry['roi_id'] == 1
    params = entry['srf_params']
    assert params['x_mean'] == pytest.approx(x0, abs=1e-3)
    assert params['y_mean'] == pytest.approx(y0, abs=1e-3)
    assert params['amplitude'] == pytest.approx(amp, rel=1e-3)
    assert abs(params['x_stddev']) == pytest.approx(sx, rel=1e-3)
    assert abs(params['y_stddev']) == pytest.approx(sy, rel=1e-3)

    assert entry['srf_fit'].dtype == np.float32
    assert entry['srf_fit'].shape == srf.shape
    np.testing.assert_allclose(entry['srf_fit'], srf, atol=1e-3 * abs(amp))
    assert entry['rf_qidx'] == pytest.approx(1., abs=1e-4)

    # Area of the 2-sigma ellipse in um^2, diameter of the circle with that area.
    assert entry['rf_area_um2'] == pytest.approx(_expected_area(sx, sy), rel=1e-3)
    assert entry['rf_cdia_um'] == pytest.approx(2 * np.sqrt(entry['rf_area_um2'] / np.pi))
    assert entry['rf_cdia_um'] == pytest.approx(4 * np.sqrt(sx * PIX_X_UM * sy * PIX_Y_UM), rel=1e-3)

    # A pure Gaussian is all center, no surround.
    assert entry['center_index'] == pytest.approx(np.sign(amp), abs=1e-4)
    assert entry['surround_index'] == pytest.approx(0., abs=1e-4)


def _noisy_srf(seed, amp=1., noise=0.05):
    rng = np.random.default_rng(seed)
    return amp * (_gauss(10., 6., 2.5, 1.5) + rng.normal(0, noise, SHAPE))


def _assert_gauss_close(entry, amp):
    params = entry['srf_params']
    assert np.sign(params['amplitude']) == np.sign(amp)
    assert params['amplitude'] == pytest.approx(amp, rel=0.1)
    assert params['x_mean'] == pytest.approx(10., abs=0.2)
    assert params['y_mean'] == pytest.approx(6., abs=0.2)
    assert abs(params['x_stddev']) == pytest.approx(2.5, rel=0.1)
    assert abs(params['y_stddev']) == pytest.approx(1.5, rel=0.1)
    assert 0.7 < entry['rf_qidx'] < 1.


@pytest.mark.xfail(strict=True, reason="BUG: Gauss fit collapses to amplitude 0 / stddev 0 for some clean noisy RFs")
def test_gauss_make_noisy_rfs_fit_reliably():
    # SNR 20; for several noise seeds the unbounded stddev collapsed to 0 and the fit to amplitude 0 (qi 0).
    for seed in range(16):
        for amp in (1., -1.):
            table = _table(FitGauss2DRFTemplate, _noisy_srf(seed, amp))
            _make(table)
            _assert_gauss_close(table.inserted[0], amp)


@pytest.mark.xfail(strict=True, reason="BUG: Gauss fit depends on the sRF scale; small sRFs stay at the initial guess")
@pytest.mark.parametrize('amp', [1e-3, 1e-2])
def test_gauss_make_is_scale_invariant(amp):
    srf = _gauss(12.3, 8.7, 2., 3., amp)
    table = _table(FitGauss2DRFTemplate, srf)
    _make(table)
    entry, = table.inserted
    params = entry['srf_params']
    assert params['amplitude'] == pytest.approx(amp, rel=1e-3)
    assert params['x_mean'] == pytest.approx(12.3, abs=1e-2)
    assert params['y_mean'] == pytest.approx(8.7, abs=1e-2)
    assert entry['rf_area_um2'] == pytest.approx(_expected_area(2., 3.), rel=1e-2)
    assert entry['rf_qidx'] == pytest.approx(1., abs=1e-4)
    np.testing.assert_allclose(entry['srf_fit'], srf, atol=1e-3 * amp)


def test_gauss_make_index_relations():
    srf = _noisy_srf(seed=1, amp=-1.)
    table = _table(FitGauss2DRFTemplate, srf)
    _make(table)
    entry, = table.inserted
    _assert_gauss_close(entry, -1.)
    # Indexes are relative to the absolute sRF mass.
    assert -1 <= entry['center_index'] < 0
    assert entry['center_index'] == pytest.approx(np.sum(entry['srf_fit']) / np.sum(np.abs(srf)), rel=1e-5)
    total = np.sum(srf) / np.sum(np.abs(srf))
    assert entry['center_index'] + entry['surround_index'] == pytest.approx(total)


def test_gauss_make_dog_rf_has_opposite_surround():
    srf = _dog(amp=1.)
    table = _table(FitGauss2DRFTemplate, srf, polarity=1)
    _make(table)
    entry, = table.inserted
    assert entry['srf_params']['amplitude'] > 0
    assert entry['center_index'] > 0
    assert entry['surround_index'] < 0
    assert entry['rf_qidx'] < 1.


# --- DoG ---

@pytest.mark.parametrize('amp', [1., -1.])
@pytest.mark.parametrize('polarity', [None, 'match'])
def test_dog_make_recovers_center_and_surround(amp, polarity):
    srf = _dog(amp)
    table = _table(FitDoG2DRFTemplate, srf, polarity=int(np.sign(amp)) if polarity == 'match' else None)
    messages = _make(table)
    assert not [m for m in messages if 'Failed' in m]

    entry, = table.inserted
    params = entry['srf_params']
    assert params['x_mean_0'] == pytest.approx(12.3, abs=1e-2)
    assert params['y_mean_0'] == pytest.approx(8.7, abs=1e-2)
    assert params['amplitude_0'] == pytest.approx(amp, rel=1e-2)
    assert params['amplitude_1'] == pytest.approx(0.2 * amp, rel=1e-2)
    assert abs(params['x_stddev_0']) == pytest.approx(2., rel=1e-2)
    assert abs(params['y_stddev_0']) == pytest.approx(3., rel=1e-2)
    assert abs(params['x_stddev_1']) == pytest.approx(6., rel=1e-2)
    assert abs(params['y_stddev_1']) == pytest.approx(9., rel=1e-2)
    assert entry['rf_qidx'] == pytest.approx(1., abs=1e-4)

    for name in ['srf_fit', 'srf_center_fit', 'srf_surround_fit', 'srf_eff_center']:
        assert entry[name].dtype == np.float32
        assert entry[name].shape == srf.shape
    np.testing.assert_allclose(entry['srf_fit'], srf, atol=1e-3)
    np.testing.assert_allclose(entry['srf_center_fit'], _gauss(12.3, 8.7, 2., 3., amp), atol=1e-2)
    # The surround fit is stored with its sign, i.e. fit = center + surround.
    np.testing.assert_allclose(entry['srf_surround_fit'], -_gauss(12.3, 8.7, 6., 9., 0.2 * amp), atol=1e-2)
    np.testing.assert_allclose(entry['srf_fit'], entry['srf_center_fit'] + entry['srf_surround_fit'], atol=1e-5)

    # Effective center: the part of the fit with the center's polarity.
    eff = entry['srf_eff_center']
    assert np.all(np.sign(amp) * eff >= 0)
    np.testing.assert_allclose(eff, np.sign(amp) * np.clip(np.sign(amp) * entry['srf_fit'], 0, None), atol=1e-6)

    # The effective center is narrower than the center Gaussian, its Gaussian fit is centered on the DoG.
    ec_params = entry['srf_eff_center_params']
    assert ec_params['x_mean'] == pytest.approx(params['x_mean_0'])
    assert ec_params['y_mean'] == pytest.approx(params['y_mean_0'])
    assert np.sign(ec_params['amplitude']) == np.sign(amp)
    assert entry['rf_area_um2'] == pytest.approx(_expected_area(ec_params['x_stddev'], ec_params['y_stddev']))
    assert 0 < entry['rf_area_um2'] < _expected_area(2., 3.)
    assert entry['rf_cdia_um'] == pytest.approx(2 * np.sqrt(entry['rf_area_um2'] / np.pi))

    total = np.sum(srf) / np.sum(np.abs(srf))
    assert entry['center_index'] == pytest.approx(np.sum(eff) / np.sum(np.abs(srf)), rel=1e-5)
    assert np.sign(entry['center_index']) == np.sign(amp)
    assert np.sign(entry['surround_index']) == -np.sign(amp)
    assert entry['center_index'] + entry['surround_index'] == pytest.approx(total, abs=1e-5)


def _patched_dog_fit(monkeypatch, eff_polarity, gauss_params=None):
    srf = _dog(1.)
    params = dict(x_mean_0=12., y_mean_0=8.)
    calls = []

    def fake_fit(srf_, kind='gaussian', polarity=None, center=None):
        calls.append(dict(kind=kind, polarity=polarity, center=center))
        if kind == 'dog':
            return srf, srf, np.zeros_like(srf), params, eff_polarity, 0.9
        return srf, gauss_params, 0.9

    monkeypatch.setattr(spatial_rf, 'fit_rf_model', fake_fit)
    return srf, calls


def test_dog_make_skips_fit_with_wrong_effective_polarity(monkeypatch):
    srf, calls = _patched_dog_fit(monkeypatch, eff_polarity=-1)
    table = _table(FitDoG2DRFTemplate, srf, polarity=1)
    messages = _make(table)
    assert table.inserted == []
    assert any('Failed to fit DoG for key' in m for m in messages)
    assert [c['kind'] for c in calls] == ['dog']
    assert calls[0]['polarity'] == 1


def test_dog_make_skips_when_center_fit_fails(monkeypatch):
    srf, calls = _patched_dog_fit(monkeypatch, eff_polarity=1, gauss_params=None)
    table = _table(FitDoG2DRFTemplate, srf)
    messages = _make(table)
    assert table.inserted == []
    assert any('Failed to fit DoG center' in m for m in messages)
    # The effective center is fitted with fixed center and the effective polarity.
    assert calls[1] == dict(kind='gauss', polarity=1, center=(12., 8.))


def test_dog_make_without_polarity_accepts_any_effective_polarity(monkeypatch):
    srf, _ = _patched_dog_fit(monkeypatch, eff_polarity=1, gauss_params=dict(x_stddev=1., y_stddev=2.))
    table = _table(FitDoG2DRFTemplate, srf)
    _make(table)
    entry, = table.inserted
    assert entry['rf_area_um2'] == pytest.approx(_expected_area(1., 2.))


def test_dog_make_mismatching_fixed_polarity_on_off_rf():
    # OFF center with ON surround, fitted as ON: either skipped or an ON effective center.
    table = _table(FitDoG2DRFTemplate, _dog(-1.), polarity=1)
    _make(table)
    for entry in table.inserted:
        assert np.all(entry['srf_eff_center'] >= 0)
        assert entry['rf_qidx'] < 0.5


@pytest.mark.xfail(strict=True, reason="BUG: DoG fit depends on the sRF scale; small sRFs are not fitted")
def test_dog_make_is_scale_invariant():
    amp = 1e-2
    srf = _dog(amp)
    table = _table(FitDoG2DRFTemplate, srf)
    _make(table)
    entry, = table.inserted
    params = entry['srf_params']
    assert params['amplitude_0'] == pytest.approx(amp, rel=1e-2)
    assert params['amplitude_1'] == pytest.approx(0.2 * amp, rel=1e-2)
    assert params['x_mean_0'] == pytest.approx(12.3, abs=1e-2)
    assert entry['rf_qidx'] == pytest.approx(1., abs=1e-4)
    np.testing.assert_allclose(entry['srf_fit'], srf, atol=1e-3 * amp)
    np.testing.assert_allclose(entry['srf_center_fit'], _gauss(12.3, 8.7, 2., 3., amp), atol=1e-2 * amp)


@pytest.mark.xfail(strict=True, reason="BUG: DoG make crashes on an all-zero sRF instead of warning and skipping")
def test_dog_make_zero_srf_warns_and_skips():
    table = _table(FitDoG2DRFTemplate, np.zeros(SHAPE))
    messages = _make(table)
    assert table.inserted == []
    assert any('Failed to fit DoG' in m for m in messages)


# --- plots (smoke tests) ---

class _Rows(FakeRel):
    primary_key = ['roi_id']

    def to_pandas(self):
        return pd.DataFrame(self.rows)


def _plot_table(cls, methods, entry, srf):
    rows = _Rows(rows=[entry])
    namespace = {name: getattr(cls, name) for name in methods}
    namespace.update(primary_key=['roi_id'], __and__=lambda self, other: rows,
                     proj=lambda self, *args: rows, to_arrays=lambda self, *a: rows.to_arrays(*a))
    table = type(f'Plot{cls.__name__}', (), namespace)()
    table.split_rf_table = FakeRel(dict(srf=srf))
    return table


@pytest.fixture
def no_show(monkeypatch):
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda *a, **k: None)
    yield
    plt.close('all')


@pytest.mark.parametrize('cls', [FitGauss2DRFTemplate, FitDoG2DRFTemplate])
def test_plot_methods_run(cls, no_show, capsys):
    srf = _dog(1.) if cls is FitDoG2DRFTemplate else _gauss(12.3, 8.7, 2., 3.)
    fit_table = _table(cls, srf)
    _make(fit_table)
    entry = dict(fit_table.inserted[0], preprocess_id=1)

    methods = ['plot1', 'plot'] + (['plot_multiple'] if cls is FitGauss2DRFTemplate else [])
    table = _plot_table(cls, methods, entry, srf)
    table.plot1(dict(roi_id=1, other=2))
    table.plot()
    assert 'preprocess_id' in capsys.readouterr().out
    if cls is FitGauss2DRFTemplate:
        table.plot_multiple()


def test_dog_make_plot_flag_calls_plot1(monkeypatch):
    table = _table(FitDoG2DRFTemplate, _dog(1.), methods=('make',))
    plotted = []
    table.plot1 = lambda key: plotted.append(key)
    _make(table, dict(roi_id=3), plot=True)
    assert plotted == [dict(roi_id=3)]
