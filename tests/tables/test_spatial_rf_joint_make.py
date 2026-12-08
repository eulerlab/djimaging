"""FitSRFJointParamsTemplate / FitSRFJointTemplate on synthetic spatial RFs (fake relations, no database)."""
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

from djimaging.tables.receptivefield import spatial_rf_joint
from djimaging.tables.receptivefield.spatial_rf_joint import FitSRFJointParamsTemplate, FitSRFJointTemplate
from tests.tables._fake_dj import FakeRel, FilterRel, make_fake

PIX_X_UM, PIX_Y_UM = 30., 20.
SHAPE = (20, 30)  # (ny, nx)
PRIOR_X, PRIOR_Y = (SHAPE[1] - 1) / 2, (SHAPE[0] - 1) / 2
FLOAT_ATTRS = ['rf_qidx', 'rf_area_um2', 'rf_cdia_um', 'rf_dx_um', 'rf_dy_um', 'center_index', 'surround_index']


def _gauss(x0, y0, sx, sy, amp=1., shape=SHAPE):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return amp * np.exp(-0.5 * (((xx - x0) / sx) ** 2 + ((yy - y0) / sy) ** 2))


def _params(kind='gauss', **kwargs):
    params = dict(kind=kind, center_prior_sd_um=200., center_prior_weight=0., coupling_weight=0.,
                  surround_ratio_min=2., surround_ratio_max=10.)
    params.update(kwargs)
    return params


class _HeadingRel(FilterRel):
    """FilterRel with a heading (attribute names)."""

    @property
    def heading(self):
        return type('Heading', (), dict(names=list(self.rows[0]) if self.rows else []))()


def _table(rows, kind='gauss', stim_dict=None, primary_key=('roi_id', 'color_idx'), split_rf_params_table=None,
           **params):
    split_rf_table = FilterRel(rows=rows, primary_key=list(primary_key))
    if split_rf_params_table is not None:
        split_rf_table.split_rf_params_table = split_rf_params_table
    if stim_dict is None:
        stim_dict = dict(pix_scale_x_um=PIX_X_UM, pix_scale_y_um=PIX_Y_UM)
    table = make_fake(FitSRFJointTemplate, ['make', '_order_by', '_fetch_srf_pix_scale'],
                      _color_attr='color_idx', split_rf_table=split_rf_table,
                      stimulus_table=FakeRel(dict(stim_dict=stim_dict)),
                      params_table=FakeRel(_params(kind, **params)))
    table.insert = lambda entries, **kwargs: table.inserted.extend(dict(e) for e in entries)
    return table


def _make(table, key=None):
    key = dict(roi_id=1) if key is None else key
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        table.make(key)
    return [str(wi.message) for wi in w]


def _expected_area(sx, sy, pix_x=PIX_X_UM, pix_y=PIX_Y_UM):
    return np.pi * (2 * sx * pix_x) * (2 * sy * pix_y)


# --- Params ---

def test_add_default_inserts_defaults_and_overrides():
    table = make_fake(FitSRFJointParamsTemplate, ['add_default'])
    table.add_default()
    table.add_default(fit_srf_params_id=2, kind='gauss', coupling_weight=0.)
    default, custom = table.inserted
    assert default == dict(fit_srf_params_id=1, kind='dog', center_prior_sd_um=200., center_prior_weight=0.05,
                           coupling_weight=0.05, surround_ratio_min=2., surround_ratio_max=10.)
    assert custom == dict(default, fit_srf_params_id=2, kind='gauss', coupling_weight=0.)


def test_add_default_rejects_unknown_kind():
    table = make_fake(FitSRFJointParamsTemplate, ['add_default'])
    with pytest.raises(ValueError, match='kind'):
        table.add_default(kind='gaussian')
    assert table.inserted == []


def test_definitions():
    params_def = vars(FitSRFJointParamsTemplate)['definition'].fget(None)
    for attr in ['fit_srf_params_id', 'kind', 'center_prior_sd_um', 'coupling_weight', 'surround_ratio_max']:
        assert attr in params_def
    definition = vars(FitSRFJointTemplate)['definition'].fget(None)
    assert '-> self.split_rf_table' in definition and '-> self.params_table' in definition
    for attr in ['srf_fit', 'srf_center_fit', 'srf_params'] + FLOAT_ATTRS:
        assert attr in definition


# --- key_source / _order_by ---

def test_key_source_one_job_per_rf_without_color(monkeypatch):
    calls = []

    class FakeU:
        def __init__(self, *attrs):
            calls.append(attrs)

        def aggr(self, group):
            return self

        def __mul__(self, other):
            return ('key_source', other)

    monkeypatch.setattr(spatial_rf_joint.dj, 'U', FakeU)
    params_table = FakeRel(dict(fit_srf_params_id=1))
    table = make_fake(FitSRFJointTemplate, [], _color_attr='color_idx', params_table=params_table,
                      split_rf_table=FakeRel(primary_key=['roi_id', 'color_idx', 'split_rf_params_id']))
    key_source = vars(FitSRFJointTemplate)['key_source'].fget
    assert key_source(table) == ('key_source', params_table)
    assert calls == [('roi_id', 'split_rf_params_id')]


def test_key_source_unbound_tables_is_none():
    key_source = vars(FitSRFJointTemplate)['key_source'].fget
    assert key_source(make_fake(FitSRFJointTemplate, [], _color_attr='color_idx', split_rf_table=None,
                                params_table=None)) is None


def test_order_by_color_only_if_in_primary_key():
    table = make_fake(FitSRFJointTemplate, ['_order_by'], _color_attr='color_idx')
    assert table._order_by(FakeRel(primary_key=['roi_id', 'color_idx'])) == 'color_idx'
    assert table._order_by(FakeRel(primary_key=['roi_id'])) is None


# --- _fetch_srf_pix_scale ---

STIM = dict(pix_scale_x_um=PIX_X_UM, pix_scale_y_um=PIX_Y_UM)


@pytest.mark.parametrize('missing', ['pix_scale_x_um', 'pix_scale_y_um'])
def test_pix_scale_missing_raises(missing):
    table = _table([])
    stim_dict = {k: v for k, v in STIM.items() if k != missing}
    with pytest.raises(ValueError, match='Pixel size'):
        table._fetch_srf_pix_scale(dict(roi_id=1), stim_dict)


def test_pix_scale_without_params_table_keeps_x_and_y():
    assert _table([])._fetch_srf_pix_scale(dict(roi_id=1), STIM) == (PIX_X_UM, PIX_Y_UM)


def test_pix_scale_params_table_without_upsampling_attr():
    params_table = _HeadingRel(rows=[dict(split_rf_params_id=1, method='SVD')])
    table = _table([], split_rf_params_table=params_table)
    assert table._fetch_srf_pix_scale(dict(roi_id=1), STIM) == (PIX_X_UM, PIX_Y_UM)


@pytest.mark.parametrize('upsample, expected_scale', [(0, 1), (1, 1), (2, 2), (5, 5)])
def test_pix_scale_divided_by_upsampling(upsample, expected_scale):
    params_table = _HeadingRel(rows=[dict(split_rf_params_id=1, upsample_srf_scale=upsample),
                                     dict(split_rf_params_id=2, upsample_srf_scale=7)])
    table = _table([], split_rf_params_table=params_table)
    pix_x, pix_y = table._fetch_srf_pix_scale(dict(roi_id=1, split_rf_params_id=1), STIM)
    assert pix_x == pytest.approx(PIX_X_UM / expected_scale)
    assert pix_y == pytest.approx(PIX_Y_UM / expected_scale)


def test_pix_scale_ambiguous_upsampling_raises():
    params_table = _HeadingRel(rows=[dict(split_rf_params_id=1, upsample_srf_scale=2),
                                     dict(split_rf_params_id=2, upsample_srf_scale=3)])
    table = _table([], split_rf_params_table=params_table)
    with pytest.raises(ValueError, match='upsample_srf_scale'):
        table._fetch_srf_pix_scale(dict(roi_id=1), STIM)


# --- make ---

@pytest.mark.parametrize('kind', ['gauss', 'dog'])
@pytest.mark.parametrize('amp', [1., -1.])
def test_make_single_srf_without_color_recovers_parameters(kind, amp):
    x0, y0, sx, sy = 10.3, 12.2, 2., 3.
    srf = _gauss(x0, y0, sx, sy, amp)
    table = _table([dict(roi_id=1, srf=srf)], kind=kind, primary_key=('roi_id',))
    key = dict(roi_id=1)
    assert _make(table, key) == []
    assert key == dict(roi_id=1)

    entry, = table.inserted
    assert set(entry) == {'roi_id', 'srf_fit', 'srf_center_fit', 'srf_params'} | set(FLOAT_ATTRS)
    params = entry['srf_params']
    assert params['x_mean'] == pytest.approx(x0, abs=0.02)
    assert params['y_mean'] == pytest.approx(y0, abs=0.02)
    assert params['x_stddev'] == pytest.approx(sx, rel=0.02)
    assert params['y_stddev'] == pytest.approx(sy, rel=0.02)
    assert params['polarity'] == np.sign(amp)
    assert entry['rf_qidx'] == pytest.approx(params['r2']) and entry['rf_qidx'] > 0.99

    for name in ['srf_fit', 'srf_center_fit']:
        assert entry[name].dtype == np.float32 and entry[name].shape == SHAPE
    np.testing.assert_allclose(entry['srf_fit'], srf, atol=0.02)

    # Pixel coordinates -> microns with the scale of the respective axis.
    assert entry['rf_dx_um'] == pytest.approx((x0 - PRIOR_X) * PIX_X_UM, abs=1.)
    assert entry['rf_dy_um'] == pytest.approx((y0 - PRIOR_Y) * PIX_Y_UM, abs=1.)
    assert entry['rf_area_um2'] == pytest.approx(_expected_area(sx, sy), rel=0.03)
    assert entry['rf_cdia_um'] == pytest.approx(2 * np.sqrt(entry['rf_area_um2'] / np.pi))
    assert entry['center_index'] == pytest.approx(np.sign(amp), abs=0.02)
    assert entry['surround_index'] == pytest.approx(0., abs=0.02)


def test_make_dog_center_and_surround_indices():
    x0, y0 = 14., 9.
    srf = _gauss(x0, y0, 1.5, 1.5) - 0.2 * _gauss(x0, y0, 4.5, 4.5)
    table = _table([dict(roi_id=1, color_idx=0, srf=srf)], kind='dog')
    _make(table)
    entry, = table.inserted
    params = entry['srf_params']
    assert params['surround_ratio'] == pytest.approx(3., rel=0.05)
    assert params['surround_rel_amp'] == pytest.approx(0.2, rel=0.05)
    center = _gauss(x0, y0, 1.5, 1.5)
    np.testing.assert_allclose(entry['srf_center_fit'], center, atol=0.01)
    assert entry['center_index'] == pytest.approx(center.sum() / np.abs(srf).sum(), rel=0.02)
    assert entry['surround_index'] == pytest.approx((srf - center).sum() / np.abs(srf).sum(), rel=0.02)
    assert entry['surround_index'] < 0 < entry['center_index']


def test_make_colors_keep_their_keys_and_srfs():
    # Rows are given in reverse color order; each color's fit must stay with its key and its own sRF.
    gauss = {0: (12., 8., 2., 3., 1.), 1: (13., 9., 1.5, 1.5, -0.5), 2: (11., 10., 3., 2., 2.)}
    rows = [dict(roi_id=1, color_idx=c, srf=_gauss(*gauss[c])) for c in (2, 1, 0)]
    table = _table(rows)  # no coupling: the coupling pulls weak colors towards strong ones (by design)
    assert _make(table) == []
    assert [e['color_idx'] for e in table.inserted] == [0, 1, 2]
    for entry in table.inserted:
        x0, y0, sx, sy, amp = gauss[entry['color_idx']]
        assert entry['roi_id'] == 1
        params = entry['srf_params']
        assert params['amplitude'] == pytest.approx(amp, rel=0.05)
        assert params['x_mean'] == pytest.approx(x0, abs=0.1)
        assert params['y_mean'] == pytest.approx(y0, abs=0.1)
        # (sx, sy, theta) and (sy, sx, theta +- pi/2) are the same Gaussian; which one the optimizer returns
        # depends on the platform
        swapped = abs(abs(params['theta']) - np.pi / 2) < np.pi / 4
        exp_x, exp_y = (sy, sx) if swapped else (sx, sy)
        assert params['x_stddev'] == pytest.approx(exp_x, rel=0.05)
        assert params['y_stddev'] == pytest.approx(exp_y, rel=0.05)
        assert entry['rf_area_um2'] == pytest.approx(_expected_area(sx, sy), rel=0.05)
        np.testing.assert_allclose(entry['srf_fit'], _gauss(x0, y0, sx, sy, amp), atol=0.05 * abs(amp))
        assert entry['center_index'] == pytest.approx(np.sign(amp), abs=0.05)


def test_make_only_fits_rows_of_key():
    rows = [dict(roi_id=r, color_idx=c, srf=_gauss(10. + r, 8., 2., 2.)) for r in (1, 2) for c in (0, 1)]
    table = _table(rows)
    _make(table, dict(roi_id=2))
    assert [(e['roi_id'], e['color_idx']) for e in table.inserted] == [(2, 0), (2, 1)]
    assert all(e['srf_params']['x_mean'] == pytest.approx(12., abs=0.05) for e in table.inserted)


def test_make_stimulus_offset_shifts_prior_and_reference():
    # Recording field at stimulus center minus the offset: an RF exactly there has rf_dx_um = rf_dy_um = 0.
    offset_x_um, offset_y_um = 60., -40.
    x0, y0 = PRIOR_X - offset_x_um / PIX_X_UM, PRIOR_Y - offset_y_um / PIX_Y_UM
    srf = _gauss(x0, y0, 2., 2.)
    stim_dict = dict(STIM, offset_x_um=offset_x_um, offset_y_um=offset_y_um)
    table = _table([dict(roi_id=1, color_idx=0, srf=srf)], stim_dict=stim_dict, center_prior_weight=1.)
    _make(table)
    entry, = table.inserted
    assert entry['rf_dx_um'] == pytest.approx(0., abs=0.5)
    assert entry['rf_dy_um'] == pytest.approx(0., abs=0.5)


def test_make_center_prior_sd_in_microns_per_axis():
    # The prior SD is given in microns, i.e. it is wider in pixels along the axis with the smaller pixels.
    # Same pixel offset in x and y from the prior: the pull is stronger along x (30 um pixels) than y (20 um pixels).
    d = 4.
    srf = _gauss(PRIOR_X + d, PRIOR_Y + d, 2., 2.)
    table = _table([dict(roi_id=1, color_idx=0, srf=srf)], center_prior_sd_um=60., center_prior_weight=0.5)
    _make(table)
    params = table.inserted[0]['srf_params']
    pull_x, pull_y = PRIOR_X + d - params['x_mean'], PRIOR_Y + d - params['y_mean']
    assert 0 < pull_y < pull_x


def test_make_upsampled_srf_uses_upsampled_pixel_size():
    scale = 2
    params_table = _HeadingRel(rows=[dict(split_rf_params_id=1, upsample_srf_scale=scale)])
    x0, y0, sx, sy = 10., 12., 2., 3.
    table = _table([dict(roi_id=1, split_rf_params_id=1, color_idx=0, srf=_gauss(x0, y0, sx, sy))],
                   split_rf_params_table=params_table)
    _make(table, dict(roi_id=1, split_rf_params_id=1))
    entry, = table.inserted
    pix_x, pix_y = PIX_X_UM / scale, PIX_Y_UM / scale
    assert entry['rf_area_um2'] == pytest.approx(_expected_area(sx, sy, pix_x, pix_y), rel=0.02)
    assert entry['rf_dx_um'] == pytest.approx((x0 - PRIOR_X) * pix_x, abs=0.5)
    assert entry['rf_dy_um'] == pytest.approx((y0 - PRIOR_Y) * pix_y, abs=0.5)


@pytest.mark.parametrize('bad', ['zeros', 'nan'])
def test_make_unfittable_single_srf_warns_and_skips(bad):
    srf = np.zeros(SHAPE) if bad == 'zeros' else np.full(SHAPE, np.nan)
    table = _table([dict(roi_id=1, color_idx=0, srf=srf)], kind='dog')
    assert any('Failed to fit' in m for m in _make(table))
    assert table.inserted == []


def test_make_nan_color_skips_whole_rf():
    srf_nan = _gauss(12., 8., 2., 2.)
    srf_nan[3, 4] = np.nan
    table = _table([dict(roi_id=1, color_idx=0, srf=_gauss(12., 8., 2., 2.)),
                    dict(roi_id=1, color_idx=1, srf=srf_nan)])
    assert any('Failed to fit' in m for m in _make(table))
    assert table.inserted == []


def test_make_zero_color_inserts_only_finite_values():
    table = _table([dict(roi_id=1, color_idx=0, srf=_gauss(12., 8., 2., 2.)),
                    dict(roi_id=1, color_idx=1, srf=np.zeros(SHAPE))])
    _make(table)
    for entry in table.inserted:
        for attr in FLOAT_ATTRS:
            assert np.isfinite(entry[attr]), (entry['color_idx'], attr, entry[attr])


# --- plotting ---

@pytest.fixture
def no_show(monkeypatch):
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda *a, **k: None)
    yield
    plt.close('all')


def test_plot_methods_run(no_show, capsys):
    rows = [dict(roi_id=1, color_idx=c, srf=_gauss(12., 8., 2., 2., amp)) for c, amp in [(1, -1.), (0, 1.)]]
    fit_table = _table(rows, kind='dog')
    _make(fit_table)
    srfs = {r['color_idx']: r['srf'] for r in rows}
    joined = [dict(e, srf=srfs[e['color_idx']], preprocess_id=1) for e in fit_table.inserted]
    joined_rel = FilterRel(rows=joined, primary_key=['roi_id', 'color_idx'])
    df = pd.DataFrame(joined).set_index(['roi_id', 'color_idx'])

    namespace = {name: vars(FitSRFJointTemplate)[name] for name in ['plot1', 'plot', '_order_by']}
    namespace.update(primary_key=['roi_id', 'color_idx'], _color_attr='color_idx',
                     __mul__=lambda self, other: joined_rel,
                     proj=lambda self, *args: type('P', (), dict(to_pandas=lambda s: df))())
    table = type('PlotFitSRFJoint', (), namespace)()
    table.split_rf_table = FilterRel(rows=rows)

    table.plot1(dict(roi_id=1, color_idx=1, other=3))
    import matplotlib.pyplot as plt
    fig = plt.gcf()
    titles = [ax.get_title() for ax in fig.axes]
    assert 'color_idx=0: sRF' in titles and 'color_idx=1: sRF' in titles
    table.plot()
    assert 'preprocess_id' in capsys.readouterr().out
