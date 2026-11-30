"""Tests for the module-level helpers of the correlation-map tables (normalized cross-correlation, peak shift,
fetching and cropping a pair of maps) and the cross-map ``make`` methods, computed without a database."""

import matplotlib
import numpy as np
import pytest

from djimaging.autorois.autoshift_utils import shift_img
from djimaging.tables.misc.corr_map import (
    CorrMapTemplate, CrossCondCorrMapTemplate, CrossStimCorrMapTemplate, _fetch_and_correlate_maps,
    cross_correlate_images, normalized_cross_correlation)
from tests.tables._fake_dj import FakeRel, make_fake

matplotlib.use('Agg')


def _image(shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape)


def _assert_aligned(image1, image2, x_shift, z_shift):
    """Shifting image2 by the returned shift (as plot1 does) must reproduce image1 where both are defined."""
    aligned = shift_img(image2, int(x_shift), int(z_shift), cval=np.nan)
    valid = np.isfinite(aligned)
    assert valid.sum() > 0
    np.testing.assert_allclose(aligned[valid], image1[valid])


# ---------------------------------------------------------------- normalized_cross_correlation

def test_ncc_identical_images_peak_one_at_zero_lag():
    img = _image((16, 18))
    corr = normalized_cross_correlation(img, img)
    assert corr.shape == img.shape
    assert np.max(corr) == pytest.approx(1.0)
    assert np.all(corr <= 1 + 1e-9)


def test_ncc_anticorrelated_images_give_minus_one():
    img = _image((12, 12))
    corr = normalized_cross_correlation(img, -img)
    assert np.min(corr) == pytest.approx(-1.0)


def test_ncc_invariant_to_offset_and_scale():
    img1, img2 = _image((10, 14), 1), _image((10, 14), 2)
    np.testing.assert_allclose(normalized_cross_correlation(img1, img2),
                               normalized_cross_correlation(3 * img1 + 7, 0.5 * img2 - 2))


def test_ncc_integer_dtype_matches_float():
    img1 = np.random.default_rng(3).integers(0, 255, size=(9, 11))
    img2 = np.random.default_rng(4).integers(0, 255, size=(9, 11))
    np.testing.assert_allclose(normalized_cross_correlation(img1, img2),
                               normalized_cross_correlation(img1.astype(float), img2.astype(float)))


# ---------------------------------------------------------------- cross_correlate_images

@pytest.mark.parametrize('shape', [(16, 18), (20, 20)])
def test_identical_even_images_zero_shift(shape):
    img = _image(shape)
    corr, x_shift, z_shift, max_corr = cross_correlate_images(img, img)
    assert corr.shape == shape
    assert (int(x_shift), int(z_shift)) == (0, 0)
    assert float(max_corr) == pytest.approx(1.0)


@pytest.mark.xfail(strict=True, reason="BUG: zero-lag index taken as n//2-1, off by one for odd image sizes")
@pytest.mark.parametrize('shape', [(17, 17), (17, 18), (16, 19)])
def test_identical_odd_images_zero_shift(shape):
    img = _image(shape)
    _, x_shift, z_shift, max_corr = cross_correlate_images(img, img)
    assert (int(x_shift), int(z_shift)) == (0, 0)
    assert float(max_corr) == pytest.approx(1.0)


@pytest.mark.parametrize('dx,dz', [(2, -1), (-3, 2), (0, 4), (1, 0)])
def test_shifted_even_images_recover_shift(dx, dz):
    img1 = _image((24, 26))
    img2 = np.roll(img1, (dx, dz), axis=(0, 1))
    _, x_shift, z_shift, max_corr = cross_correlate_images(img1, img2)
    _assert_aligned(img1, img2, x_shift, z_shift)
    assert (int(x_shift), int(z_shift)) == (-dx, -dz)
    assert 0.5 < float(max_corr) <= 1 + 1e-9


@pytest.mark.xfail(strict=True, reason="BUG: zero-lag index taken as n//2-1, off by one for odd image sizes")
@pytest.mark.parametrize('dx,dz', [(2, -1), (-3, 2)])
def test_shifted_odd_images_recover_shift(dx, dz):
    img1 = _image((25, 27))
    img2 = np.roll(img1, (dx, dz), axis=(0, 1))
    _, x_shift, z_shift, _ = cross_correlate_images(img1, img2)
    _assert_aligned(img1, img2, x_shift, z_shift)


def test_max_shift_restricts_peak_to_window():
    img1 = _image((30, 30))
    # image2 is a copy shifted far (8 px) plus a weaker copy shifted by 2 px
    img2 = np.roll(img1, 8, axis=0) + 0.6 * np.roll(img1, 2, axis=0)
    _, x_free, _, _ = cross_correlate_images(img1, img2)
    corr, x_win, z_win, _ = cross_correlate_images(img1, img2, max_shift=3)
    assert int(x_free) == -8
    assert (int(x_win), int(z_win)) == (-2, 0)
    # values outside the window are zeroed, inside the window kept
    c = 30 // 2 - 1
    assert np.all(corr[:c - 3, :] == 0) and np.all(corr[c + 4:, :] == 0)
    assert np.all(corr[c - 3:c + 4, c - 3:c + 4] != 0)


@pytest.mark.parametrize('max_shift', [None, 0, -1])
def test_max_shift_none_or_non_positive_means_no_restriction(max_shift):
    img1 = _image((20, 20))
    img2 = np.roll(img1, 7, axis=1)
    corr, x_shift, z_shift, _ = cross_correlate_images(img1, img2, max_shift=max_shift)
    assert (int(x_shift), int(z_shift)) == (0, -7)
    assert np.count_nonzero(corr == 0) == 0


@pytest.mark.xfail(strict=True, reason="BUG: max_shift > half the image size gives a negative slice start that wraps")
def test_max_shift_larger_than_image_means_no_restriction():
    img = _image((8, 8))
    corr, x_shift, z_shift, max_corr = cross_correlate_images(img, img, max_shift=10)
    assert (int(x_shift), int(z_shift)) == (0, 0)
    assert float(max_corr) == pytest.approx(1.0)
    np.testing.assert_allclose(corr, normalized_cross_correlation(img, img))


def test_returned_values_are_numpy_scalars_convertible():
    img = _image((10, 10))
    _, x_shift, z_shift, max_corr = cross_correlate_images(img, np.roll(img, 1, axis=0))
    assert isinstance(int(x_shift), int) and isinstance(int(z_shift), int)
    assert isinstance(float(max_corr), float)


def test_plot_runs(monkeypatch):
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda: None)
    img = _image((12, 12))
    out = cross_correlate_images(img, np.roll(img, 1, axis=1), plot=True, max_shift=3)
    assert int(out[2]) == -1
    plt.close('all')


# ---------------------------------------------------------------- _fetch_and_correlate_maps

class _FakeCorrMapTable:
    """Relation-like stand-in: ``table & key`` selects the map by stim_name, ``table()`` gives the cut margins."""

    def __init__(self, maps, cut_x, cut_z):
        self.maps, self._cut_x, self._cut_z = maps, cut_x, cut_z

    def __and__(self, key):
        return FakeRel(dict(corr_map=self.maps[key['stim_name']]))

    def __call__(self):
        return self

    get_cut_x = CorrMapTemplate.get_cut_x
    get_cut_z = CorrMapTemplate.get_cut_z


def _maps_with_nan_borders(shape, cut_x, cut_z, dx=0, dz=0):
    """A pair of maps whose cut margins (as stack_corr_image zeroes them) are NaN, so an incorrect crop shows."""
    inner = _image((shape[0] - sum(cut_x), shape[1] - sum(cut_z)), seed=5)
    maps = []
    for d in [(0, 0), (dx, dz)]:
        m = np.full(shape, np.nan)
        # stack_corr_image is called with cut_z[::-1]: the top cut (cut_z[1]) at the start of axis 1
        m[cut_x[0]:shape[0] - cut_x[1], cut_z[1]:shape[1] - cut_z[0]] = np.roll(inner, d, axis=(0, 1))
        maps.append(m)
    return maps


@pytest.mark.parametrize('cut_x,cut_z', [((1, 1), (1, 1)), ((1, 2), (3, 1)), ((0, 2), (2, 0)), ((0, 0), (0, 0))])
def test_fetch_and_correlate_maps_crops_cut_margins(cut_x, cut_z):
    shape = (20, 22)
    map_a, map_b = _maps_with_nan_borders(shape, cut_x, cut_z, dx=2, dz=-1)
    table = _FakeCorrMapTable(dict(a=map_a, b=map_b), cut_x, cut_z)
    corr, x_shift, z_shift, max_corr = _fetch_and_correlate_maps(
        table, dict(stim_name='a'), dict(stim_name='b'), max_shift=None)
    assert corr.shape == (shape[0] - sum(cut_x), shape[1] - sum(cut_z))
    assert np.all(np.isfinite(corr))
    assert 0.5 < float(max_corr) <= 1 + 1e-9


# ---------------------------------------------------------------- cross-map make / _make_compute

def test_cross_stim_make_inserts_shift_of_stimulus_pair():
    img = _image((20, 20))
    maps = dict(noise=img, chirp=np.roll(img, (1, -2), axis=(0, 1)))
    fake = make_fake(CrossStimCorrMapTemplate, ['make', '_make_compute'],
                     corr_map_table=_FakeCorrMapTable(maps, (0, 0), (0, 0)), _max_shift=5)
    fake.make(dict(field='f1', stim_A='noise', stim_B='chirp'))
    row, = fake.inserted
    assert row['stim_A'] == 'noise' and row['stim_B'] == 'chirp'
    assert (int(row['shift_x']), int(row['shift_z'])) == (-1, 2)
    assert row['cross_corr_map'].shape == (20, 20)


class _FakeCondTable(_FakeCorrMapTable):
    def __init__(self, maps, cond_attr):
        super().__init__(maps, (0, 0), (0, 0))
        self.cond_attr = cond_attr

    def __and__(self, key):
        return FakeRel(dict(corr_map=self.maps[key[self.cond_attr]]))


def test_cross_cond_make_default_split_cond():
    img = _image((20, 20))
    maps = dict(C1=img, C2=np.roll(img, 2, axis=0))
    fake = make_fake(CrossCondCorrMapTemplate, ['make', '_make_compute'],
                     corr_map_table=_FakeCondTable(maps, 'cond1'), _split_cond='cond1', _max_shift=5)
    fake.make(dict(field='f1', cond1_A='C1', cond1_B='C2'))
    row, = fake.inserted
    assert (int(row['shift_x']), int(row['shift_z'])) == (-2, 0)


@pytest.mark.xfail(strict=True, reason="BUG: _make_compute reads key['<split_cond>_A'] but the table only has cond1_A")
def test_cross_cond_make_custom_split_cond():
    # definition and key_source always name the projected attributes cond1_A / cond1_B, whatever _split_cond is
    img = _image((20, 20))
    maps = dict(C1=img, C2=np.roll(img, 2, axis=0))
    fake = make_fake(CrossCondCorrMapTemplate, ['make', '_make_compute'],
                     corr_map_table=_FakeCondTable(maps, 'cond2'), _split_cond='cond2', _max_shift=5)
    fake.make(dict(field='f1', cond1='x', cond1_A='C1', cond1_B='C2'))
    row, = fake.inserted
    assert (int(row['shift_x']), int(row['shift_z'])) == (-2, 0)
