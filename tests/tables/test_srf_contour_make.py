"""RfContoursTemplate / RfContourMetricsTemplate on synthetic sRFs with known geometry (fake relations, no database)."""
import matplotlib
import numpy as np
import pytest

from djimaging.tables.receptivefield.srf_contour import (
    RfContourMetricsTemplate, RfContoursParamsTemplate, RfContoursTemplate, _compute_contours)
from tests.tables._fake_dj import FakeRel, make_fake

matplotlib.use('Agg')

PIX_UM = 10.
SHAPE = (31, 31)
LEVELS = (0.6, 0.65, 0.7)
CONTOUR_METHODS = ['make', '_fetch_and_compute_contours', 'fetch1_pixel_size']
METRICS_METHODS = ['make', '_fetch_and_compute', 'fetch1_pixel_size']


def _gauss(x0=15., y0=15., s=3., amp=1., shape=SHAPE):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return amp * np.exp(-0.5 * (((xx - x0) / s) ** 2 + ((yy - y0) / s) ** 2))


def _expected_area(level, s=3., pix_um=PIX_UM):
    """Area of the level set {exp(-r^2 / (2 s^2)) >= level} of a unit Gaussian, in um^2."""
    return np.pi * 2 * s ** 2 * np.log(1 / level) * pix_um ** 2


def _params(**kwargs):
    params = dict(blur_std=0., blur_npix=0, upsample_srf_scale=1, norm_kind='amp_one', levels=LEVELS)
    params.update(kwargs)
    return params


def _contours_table(srf, stim_pix_um=(PIX_UM, PIX_UM), split_upsample=0, **params):
    return make_fake(
        RfContoursTemplate, CONTOUR_METHODS,
        rf_contours_params_table=FakeRel(_params(**params)),
        split_rf_table=FakeRel(dict(srf=srf), split_rf_params_table=FakeRel(dict(upsample_srf_scale=split_upsample))),
        stimulus_table=FakeRel(dict(stim_dict=dict(pix_scale_x_um=stim_pix_um[0], pix_scale_y_um=stim_pix_um[1]))),
    )


def _make_contours(srf, **kwargs):
    table = _contours_table(srf, **kwargs)
    key = dict(roi_id=1)
    table.make(key)
    assert key == dict(roi_id=1)
    entry, = table.inserted
    return table, entry


def _centroid(cntr):
    return np.mean(cntr[:-1], axis=0)


# --- Params / definitions / key sources ---

def test_params_add_default_and_overrides():
    table = make_fake(RfContoursParamsTemplate, ['add_default'])
    table.add_default()
    table.add_default(rf_contours_params_id=2, levels=(0.5,), norm_kind='none')
    default, custom = table.inserted
    assert default == dict(rf_contours_params_id=1, blur_std=0, blur_npix=0, upsample_srf_scale=5,
                           norm_kind='amp_one', levels=(0.6, 0.65, 0.7))
    assert custom['rf_contours_params_id'] == 2
    assert custom['levels'] == (0.5,)
    assert custom['norm_kind'] == 'none'
    assert custom['upsample_srf_scale'] == 5


def test_definitions():
    params_def = vars(RfContoursParamsTemplate)['definition'].fget(None)
    for attr in ['blur_std', 'blur_npix', 'upsample_srf_scale', 'norm_kind', 'levels']:
        assert attr in params_def
    contours_def = vars(RfContoursTemplate)['definition'].fget(None)
    assert '-> self.split_rf_table' in contours_def and '-> self.rf_contours_params_table' in contours_def
    for attr in ['srf_contours', 'is_single_contour', 'largest_contour_ratio', 'rf_area_um2', 'irregular_index']:
        assert attr in contours_def
    metrics_def = vars(RfContourMetricsTemplate)['definition'].fget(None)
    assert '-> self.rf_contour_table' in metrics_def
    for attr in ['center_index', 'surround_index', 'full_surround_index']:
        assert attr in metrics_def


class _Proj:
    def __init__(self, name):
        self.name = name

    def proj(self):
        return self

    def __mul__(self, other):
        return ('join', self.name, other.name)

    def __and__(self, restriction):
        return _Restricted(self.name, restriction)


class _Restricted:
    def __init__(self, name, restriction):
        self.name, self.restriction = name, restriction

    def proj(self):
        return ('proj', self.name, self.restriction)


def test_key_sources():
    contours_ks = vars(RfContoursTemplate)['key_source'].fget
    table = make_fake(RfContoursTemplate, [], split_rf_table=_Proj('split'), rf_contours_params_table=_Proj('params'))
    assert contours_ks(table) == ('join', 'split', 'params')
    assert contours_ks(make_fake(RfContoursTemplate, [], split_rf_table=None, rf_contours_params_table=None)) is None

    metrics_ks = vars(RfContourMetricsTemplate)['key_source'].fget
    table = make_fake(RfContourMetricsTemplate, [], rf_contour_table=_Proj('contours'))
    assert metrics_ks(table) == ('proj', 'contours', 'largest_contour_ratio>0')
    assert metrics_ks(make_fake(RfContourMetricsTemplate, [], rf_contour_table=None)) is None


# --- Pixel size ---

@pytest.mark.parametrize('split_upsample, expected', [(0, 20.), (1, 20.), (2, 10.), (4, 5.)])
def test_contours_pixel_size_accounts_for_split_rf_upsampling(split_upsample, expected):
    table = _contours_table(np.zeros(SHAPE), stim_pix_um=(20., 30.), split_upsample=split_upsample)
    px, py = table.fetch1_pixel_size(dict(roi_id=1))
    assert px == pytest.approx(expected)
    assert py == pytest.approx(expected * 1.5)


def test_contours_anisotropic_pixels_raise():
    table = _contours_table(_gauss(), stim_pix_um=(10., 12.))
    with pytest.raises(ValueError, match='isotropic'):
        table.make(dict(roi_id=1))
    assert table.inserted == []


# --- Contours ---

@pytest.mark.parametrize('amp', [1., -1., 0.3, -5.])
def test_contours_of_gaussian_have_known_area_and_diameter(amp):
    _, entry = _make_contours(_gauss(amp=amp))
    polarity = np.sign(amp)
    expected_levels = [lvl * polarity for lvl in LEVELS]
    assert list(entry['srf_contours'].keys()) == expected_levels
    for level, lvl in zip(expected_levels, LEVELS):
        assert len(entry['srf_contours'][level]) == 1
        area = entry['srf_contours_um2'][level][0]
        # Linear interpolation between grid samples underestimates the area of the convex peak by a few %.
        assert area == pytest.approx(_expected_area(lvl), rel=0.05)
        assert entry['srf_contours_cdia_um'][level][0] == pytest.approx(2 * np.sqrt(area / np.pi))
    # Areas shrink with increasing absolute level.
    areas = [entry['srf_contours_um2'][level][0] for level in expected_levels]
    assert areas[0] > areas[1] > areas[2]

    assert entry['is_single_contour'] == 1
    assert entry['largest_contour_ratio'] == pytest.approx(1.)
    assert entry['rf_area_um2'] == pytest.approx(_expected_area(LEVELS[0]), rel=0.05)
    assert entry['rf_cdia_um'] == pytest.approx(2 * np.sqrt(_expected_area(LEVELS[0]) / np.pi), rel=0.025)
    # A disk is convex.
    assert 0 <= entry['irregular_index'] < 0.02


def test_contour_position_is_relative_to_srf_center_in_um():
    # Gaussian 3 pixels right and 2 pixels below (in row index) the center pixel 15.
    _, entry = _make_contours(_gauss(x0=18., y0=13.))
    cntr = entry['srf_contours'][LEVELS[0]][0]
    cx, cy = _centroid(cntr)
    assert cx == pytest.approx(3 * PIX_UM, abs=0.5)
    assert cy == pytest.approx(-2 * PIX_UM, abs=0.5)


@pytest.mark.parametrize('stim_pix, split_upsample, contour_upsample', [
    (10., 0, 1), (20., 2, 1), (10., 0, 3), (40., 4, 2)])
def test_contour_area_is_invariant_to_upsampling(stim_pix, split_upsample, contour_upsample):
    """The sRF (as stored by SplitRF) is the same; only the unit conversion and the contour upsampling differ."""
    _, entry = _make_contours(_gauss(), stim_pix_um=(stim_pix, stim_pix), split_upsample=split_upsample,
                              upsample_srf_scale=contour_upsample)
    pix_um = stim_pix / split_upsample if split_upsample > 1 else stim_pix
    assert entry['rf_area_um2'] == pytest.approx(_expected_area(LEVELS[0], pix_um=pix_um), rel=0.03)
    cx, cy = _centroid(entry['srf_contours'][LEVELS[0]][0])
    assert cx == pytest.approx(0, abs=0.05 * pix_um)
    assert cy == pytest.approx(0, abs=0.05 * pix_um)


def test_contours_two_blobs_sorted_by_size():
    srf = _gauss(x0=8., y0=15., s=3.) + 0.9 * _gauss(x0=23., y0=15., s=1.5)
    _, entry = _make_contours(srf)
    for level in LEVELS:
        sizes = entry['srf_contours_um2'][level]
        assert len(sizes) == 2
        assert sizes[0] > sizes[1]
        # Largest contour belongs to the left (larger) blob.
        assert _centroid(entry['srf_contours'][level][0])[0] < 0
    assert entry['is_single_contour'] == 0
    expected_ratio = min(entry['srf_contours_um2'][lvl][0] / np.sum(entry['srf_contours_um2'][lvl]) for lvl in LEVELS)
    assert entry['largest_contour_ratio'] == pytest.approx(expected_ratio)
    assert 0.5 < entry['largest_contour_ratio'] < 1
    assert entry['rf_area_um2'] == pytest.approx(entry['srf_contours_um2'][LEVELS[0]][0])


def test_contours_open_contour_at_border_is_dropped():
    # Blob centered on the image border: its level set is cut by the border, the contour is not closed.
    _, entry = _make_contours(_gauss(x0=0., y0=15.))
    assert all(len(entry['srf_contours'][lvl]) == 0 for lvl in LEVELS)
    assert entry['is_single_contour'] == 0
    assert entry['largest_contour_ratio'] == 0.
    assert np.isnan(entry['rf_area_um2'])
    assert np.isnan(entry['rf_cdia_um'])
    assert np.isnan(entry['irregular_index'])


def test_contours_constant_srf_without_normalization_has_no_contours():
    _, entry = _make_contours(np.zeros(SHAPE), norm_kind='none')
    assert entry['largest_contour_ratio'] == 0.
    assert np.isnan(entry['rf_area_um2'])


def test_contours_norm_none_uses_absolute_levels():
    # Without normalization a Gaussian of amplitude 0.5 never reaches level 0.6.
    _, entry = _make_contours(_gauss(amp=0.5), norm_kind='none', levels=(0.3, 0.6))
    assert len(entry['srf_contours'][0.3]) == 1
    assert entry['srf_contours_um2'][0.3][0] == pytest.approx(_expected_area(0.6), rel=0.03)
    assert entry['srf_contours'][0.6] == []


def test_contours_blur_widens_contour():
    _, sharp = _make_contours(_gauss())
    _, blurred = _make_contours(_gauss(), blur_std=1., blur_npix=3)
    # Blurring a Gaussian with sigma 3 by sigma 1 gives sigma sqrt(10); amp_one renormalizes the peak.
    assert blurred['rf_area_um2'] > sharp['rf_area_um2']
    assert blurred['rf_area_um2'] == pytest.approx(_expected_area(LEVELS[0], s=np.sqrt(10.)), rel=0.03)


def test_compute_contours_plot_runs():
    contours, areas, cdias = _compute_contours(
        _gauss(), PIX_UM, 'amp_one', 0, 0, 1, list(LEVELS), plot=True, title='roi')
    assert list(contours.keys()) == list(LEVELS)


def test_contours_plot1_recomputes_and_checks():
    table, entry = _make_contours(_gauss())
    plot1 = vars(RfContoursTemplate)['plot1']
    fake = make_fake(RfContoursTemplate, ['_fetch_and_compute_contours', 'fetch1_pixel_size'],
                     rf_contours_params_table=table.rf_contours_params_table, split_rf_table=table.split_rf_table,
                     stimulus_table=table.stimulus_table)

    class _Self(FakeRel):
        def __getattr__(self, name):
            return getattr(fake, name)

    plot1(_Self(entry, primary_key=['roi_id']), dict(roi_id=1))

    entry['srf_contours_um2'] = {lvl: [2 * a for a in v] for lvl, v in entry['srf_contours_um2'].items()}
    with pytest.raises(ValueError, match='do not match'):
        plot1(_Self(entry, primary_key=['roi_id']), dict(roi_id=1))


# --- Metrics ---

def _metrics_table(contours_table, contour_entry, d_inner=20, d_outer=120):
    rf_contour_table = FakeRel(
        contour_entry,
        rf_contours_params_table=contours_table.rf_contours_params_table,
        split_rf_table=contours_table.split_rf_table,
        fetch1_pixel_size=contours_table.fetch1_pixel_size,
    )
    return make_fake(RfContourMetricsTemplate, METRICS_METHODS, rf_contour_table=rf_contour_table,
                     _d_inner=d_inner, _d_outer=d_outer)


def _make_metrics(srf, d_inner=20, d_outer=120, **kwargs):
    contours_table, contour_entry = _make_contours(srf, **kwargs)
    table = _metrics_table(contours_table, contour_entry, d_inner=d_inner, d_outer=d_outer)
    table.make(dict(roi_id=1))
    entry, = table.inserted
    return table, entry


@pytest.mark.parametrize('split_upsample, contour_upsample, expected', [
    (0, 1, 10.), (2, 1, 5.), (0, 5, 2.), (2, 5, 1.)])
def test_metrics_pixel_size_includes_contour_upsampling(split_upsample, contour_upsample, expected):
    contours_table = _contours_table(_gauss(), split_upsample=split_upsample, upsample_srf_scale=contour_upsample)
    table = _metrics_table(contours_table, {})
    px, py = table.fetch1_pixel_size(dict(roi_id=1))
    assert px == pytest.approx(expected)
    assert py == pytest.approx(expected)


@pytest.mark.parametrize('amp', [1., -1.])
def test_metrics_of_dog(amp):
    srf = amp * (_gauss(s=2.) - 0.3 * _gauss(s=6.))
    _, entry = _make_metrics(srf, d_inner=0, d_outer=1000)
    assert entry['roi_id'] == 1
    assert np.sign(entry['center_index']) == np.sign(amp)
    assert np.sign(entry['surround_index']) == -np.sign(amp)
    # d_inner=0 and a surround covering the whole sRF: center + surround = everything.
    total = np.sum(srf) / np.sum(np.abs(srf))
    assert entry['center_index'] + entry['full_surround_index'] == pytest.approx(total, abs=0.02)
    assert entry['surround_index'] == pytest.approx(entry['full_surround_index'])


def test_metrics_center_index_of_disk_srf():
    """sRF = 1 on a disk of radius 5 pixels, -0.1 elsewhere: the contour at 0.6 follows the disk edge."""
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    disk = (xx - 15) ** 2 + (yy - 15) ** 2 <= 25
    srf = np.where(disk, 1., -0.1)
    _, entry = _make_metrics(srf, d_inner=0, d_outer=1000, norm_kind='none', levels=(0.5,))
    expected_center = np.sum(srf[disk]) / np.sum(np.abs(srf))
    expected_surround = np.sum(srf[~disk]) / np.sum(np.abs(srf))
    assert entry['center_index'] == pytest.approx(expected_center, rel=0.05)
    assert entry['full_surround_index'] == pytest.approx(expected_surround, rel=0.05)


def test_metrics_border_excludes_ring_around_center():
    srf = _gauss(s=2.) - 0.3 * _gauss(s=6.)
    _, no_border = _make_metrics(srf, d_inner=0, d_outer=1000)
    _, border = _make_metrics(srf, d_inner=30, d_outer=60)
    assert border['center_index'] == pytest.approx(no_border['center_index'])
    # The excluded ring around the center changes the surround (it holds the positive flank of the center).
    assert border['full_surround_index'] < no_border['full_surround_index'] < 0
    assert abs(border['surround_index']) <= abs(border['full_surround_index']) + 1e-9


@pytest.mark.parametrize('contour_upsample', [1, 3])
def test_metrics_invariant_to_contour_upsampling(contour_upsample):
    srf = _gauss(s=2.) - 0.3 * _gauss(s=6.)
    _, ref = _make_metrics(srf, upsample_srf_scale=1)
    _, entry = _make_metrics(srf, upsample_srf_scale=contour_upsample)
    for name in ['center_index', 'surround_index', 'full_surround_index']:
        assert entry[name] == pytest.approx(ref[name], abs=0.05)


def test_metrics_anisotropic_pixels_raise():
    contours_table, contour_entry = _make_contours(_gauss())
    contours_table.stimulus_table = FakeRel(dict(stim_dict=dict(pix_scale_x_um=10., pix_scale_y_um=11.)))
    table = _metrics_table(contours_table, contour_entry)
    with pytest.raises(ValueError, match='isotropic'):
        table.make(dict(roi_id=1))


def test_metrics_plot1_recomputes_and_checks():
    contours_table, contour_entry = _make_contours(_gauss(s=2.) - 0.3 * _gauss(s=6.))
    table = _metrics_table(contours_table, contour_entry)
    table.make(dict(roi_id=1))
    entry, = table.inserted
    plot1 = vars(RfContourMetricsTemplate)['plot1']

    class _Self(FakeRel):
        def __getattr__(self, name):
            return getattr(table, name)

    plot1(_Self(entry, primary_key=['roi_id']), dict(roi_id=1))
    entry['center_index'] += 0.5
    with pytest.raises(ValueError, match='do not match'):
        plot1(_Self(entry, primary_key=['roi_id']), dict(roi_id=1))


@pytest.mark.xfail(strict=True, reason="BUG: with norm_kind='zero_one' an OFF sRF (min 0 after normalization) "
                                       "never reaches the negated levels, so it gets no contours")
def test_contours_zero_one_normalization_is_polarity_symmetric():
    _, on = _make_contours(_gauss(amp=1.), norm_kind='zero_one')
    _, off = _make_contours(_gauss(amp=-1.), norm_kind='zero_one')
    assert on['rf_area_um2'] == pytest.approx(_expected_area(LEVELS[0]), rel=0.05)
    assert off['rf_area_um2'] == pytest.approx(on['rf_area_um2'])
    assert off['largest_contour_ratio'] == pytest.approx(1.)
