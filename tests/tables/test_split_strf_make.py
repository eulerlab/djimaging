"""SplitRFParamsTemplate / SplitRFTemplate table methods on synthetic STRFs (fake relations, no database).

The split maths (split_rf_utils) is tested in tests/utils/test_split_rf_utils.py; `_make_compute` in
tests/tables/test_rf_table_helpers.py. Here: params defaults, key source, make (time axis, sign convention,
colours) and plots.
"""
import warnings

import matplotlib

matplotlib.use('Agg')

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

from djimaging.tables.receptivefield.split_strf import SplitRFParamsTemplate, SplitRFTemplate  # noqa: E402
from djimaging.utils.receptive_fields.split_rf_utils import merge_strf  # noqa: E402
from tests.tables._fake_dj import FakeRel, FilterRel, make_fake  # noqa: E402

RF_TIME = np.linspace(-0.95, 0., 20)
PARAMS = dict(method='SVD', blur_std=0., blur_npix=1, upsample_srf_scale=0, peak_nstd=1., npeaks_max=0)


def _trf(rf_time=RF_TIME):
    return np.exp(-0.5 * ((rf_time + 0.2) / 0.05) ** 2) - 0.4 * np.exp(-0.5 * ((rf_time + 0.5) / 0.08) ** 2)


def _srf(y0=2, x0=9, shape=(8, 12)):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return np.exp(-0.5 * ((yy - y0) ** 2 + (xx - x0) ** 2) / 1.5 ** 2)


def _table(strf, rf_time=RF_TIME, params=None, rf_row=None, params_rf_time=None, **attrs):
    row = dict(rf=strf, rf_time=rf_time) if rf_row is None else rf_row
    rf_table = FakeRel(row)
    if params_rf_time is not None:
        rf_table.params_table = FakeRel(dict(rf_time=params_rf_time))
    attrs.setdefault('_max_dt_future', np.inf)
    table = make_fake(SplitRFTemplate, ['make', '_make_compute', 'fetch1_rf_time'],
                      rf_table=rf_table, split_rf_params_table=FakeRel({**PARAMS, **(params or {})}), **attrs)
    table.insert = lambda rows, **kwargs: [table.insert1(r) for r in rows]
    return table


def _make(table, key=None):
    key = dict(roi_id=1, split_rf_params_id=1) if key is None else key
    key_before = dict(key)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        table.make(key)
    assert key == key_before
    return table.inserted


# --- SplitRFParamsTemplate ---

def _params_fake(color_idxs=None):
    return make_fake(SplitRFParamsTemplate, ['add_default'], _color_idxs=color_idxs)


def test_params_definition_without_and_with_colors():
    definition = vars(SplitRFParamsTemplate)['definition'].fget
    plain = definition(_params_fake())
    assert 'split_rf_params_id' in plain and 'color_idx' not in plain
    colored = definition(_params_fake(color_idxs=[0, 1]))
    pk, secondary = colored.split('---')
    assert 'color_idx' in pk and 'color_idx' not in secondary
    for attr in ['method', 'blur_std', 'blur_npix', 'upsample_srf_scale', 'peak_nstd', 'npeaks_max']:
        assert attr in secondary


def test_params_add_default_single_row():
    table = _params_fake()
    table.add_default()
    entry, = table.inserted
    assert entry == dict(split_rf_params_id=1, blur_std=1., blur_npix=1, method='SVD', upsample_srf_scale=0,
                         peak_nstd=1, npeaks_max=0)


def test_params_add_default_overrides():
    table = _params_fake()
    table.add_default(split_rf_params_id=3, method='sd', upsample_srf_scale=2)
    entry, = table.inserted
    assert entry['split_rf_params_id'] == 3 and entry['method'] == 'sd' and entry['upsample_srf_scale'] == 2
    assert entry['blur_std'] == 1.


def test_params_add_default_one_row_per_color():
    table = _params_fake(color_idxs=[0, 2])
    table.add_default(blur_std=0.)
    assert [e['color_idx'] for e in table.inserted] == [0, 2]
    assert all(e['blur_std'] == 0. and e['split_rf_params_id'] == 1 for e in table.inserted)


# --- SplitRFTemplate definition / key source ---

def test_definition_references_upstream_tables():
    definition = vars(SplitRFTemplate)['definition'].fget(None)
    pk, secondary = definition.split('---')
    assert '-> self.rf_table' in pk and '-> self.split_rf_params_table' in pk
    for attr in ['srf', 'trf', 'polarity', 'split_qidx', 'trf_peak_idxs']:
        assert attr in secondary


class _ProjRel:
    def __init__(self, name):
        self.name = name

    def proj(self):
        return self

    def __mul__(self, other):
        return ('join', self.name, other.name)


def test_key_source_is_join_of_projections():
    key_source = vars(SplitRFTemplate)['key_source'].fget
    table = make_fake(SplitRFTemplate, [], rf_table=_ProjRel('rf'), split_rf_params_table=_ProjRel('params'))
    assert key_source(table) == ('join', 'rf', 'params')
    # Unbound upstream table: no key source instead of an error.
    assert key_source(make_fake(SplitRFTemplate, [], rf_table=None, split_rf_params_table=None)) is None


# --- make ---

@pytest.mark.parametrize('sign', [1, -1])
def test_make_svd_single_rf(sign):
    strf = sign * merge_strf(_srf(), _trf())
    entry, = _make(_table(strf))
    assert entry['roi_id'] == 1 and entry['split_rf_params_id'] == 1
    assert 'color_idx' not in entry
    assert entry['srf'].dtype == np.float32 and entry['trf'].dtype == np.float32
    assert entry['srf'].shape == (8, 12) and entry['trf'].shape == (20,)
    assert entry['split_qidx'] == pytest.approx(1.)
    # Sign convention: positive tRF (latest peak), sRF carries the sign; product reconstructs the STRF.
    peak_idxs = entry['trf_peak_idxs']
    assert entry['trf'][peak_idxs[-1]] > 0
    assert np.sign(entry['srf'][2, 9]) == sign
    assert entry['polarity'] == 1
    np.testing.assert_allclose(merge_strf(entry['srf'], entry['trf']), strf, atol=1e-5)
    # Peaks in lags: main peak at -0.2 s, rebound at -0.5 s, on the RF's time axis.
    np.testing.assert_allclose(RF_TIME[peak_idxs], [-0.5, -0.2], atol=0.03)


@pytest.mark.parametrize('sign', [1, -1])
def test_make_svd_latest_peak_sets_sign_not_largest_lobe(sign):
    """Biphasic tRF whose early lobe is larger than the latest peak: still the latest peak is made positive."""
    trf = 0.5 * np.exp(-0.5 * ((RF_TIME + 0.2) / 0.05) ** 2) - np.exp(-0.5 * ((RF_TIME + 0.5) / 0.08) ** 2)
    strf = sign * merge_strf(_srf(), trf)
    entry, = _make(_table(strf))
    assert entry['trf'][entry['trf_peak_idxs'][-1]] > 0
    assert RF_TIME[entry['trf_peak_idxs'][-1]] == pytest.approx(-0.2, abs=0.03)
    assert np.sign(entry['srf'][2, 9]) == sign
    assert entry['polarity'] == 1
    np.testing.assert_allclose(merge_strf(entry['srf'], entry['trf']), strf, atol=1e-5)


@pytest.mark.parametrize('method', ['sd', 'peak'])
def test_make_other_methods_keep_polarity_in_trf(method):
    strf = -merge_strf(_srf(), _trf())
    entry, = _make(_table(strf, params=dict(method=method)))
    assert entry['polarity'] == -1
    assert entry['trf'][entry['trf_peak_idxs'][-1]] < 0
    assert entry['split_qidx'] == pytest.approx(1., abs=0.01)


def test_make_upsampled_srf():
    entry, = _make(_table(merge_strf(_srf(), _trf()), params=dict(upsample_srf_scale=3)))
    assert entry['srf'].shape == (24, 36)
    assert entry['split_qidx'] == pytest.approx(1.)


def test_make_blur_keeps_shapes():
    rng = np.random.default_rng(0)
    strf = merge_strf(_srf(), _trf()) + rng.normal(0, 0.05, (20, 8, 12))
    entry, = _make(_table(strf, params=dict(blur_std=1., blur_npix=2)))
    assert entry['srf'].shape == (8, 12)
    assert np.unravel_index(np.argmax(np.abs(entry['srf'])), (8, 12)) == (2, 9)
    assert 0.5 < entry['split_qidx'] <= 1.


def test_make_2d_strf_time_by_space():
    """E.g. a 1-D flicker with several channels: (time, n) is split into a tRF and a 1-D sRF."""
    srf = np.array([1., -0.5, 0.2])
    strf = merge_strf(srf, _trf())
    entry, = _make(_table(strf))
    assert entry['srf'].shape == (3,)
    np.testing.assert_allclose(entry['srf'] / entry['srf'][0], srf / srf[0], rtol=1e-5)
    np.testing.assert_allclose(merge_strf(entry['srf'], entry['trf']), strf, atol=1e-5)
    assert entry['split_qidx'] == pytest.approx(1.)


def test_make_uses_rf_time_of_rf_table():
    """The future limit applies to the RF's own time axis: an acausal peak must not set the polarity."""
    rf_time = np.linspace(-0.6, 0.35, 20)
    trf = _trf(rf_time) - 2. * np.exp(-0.5 * ((rf_time - 0.25) / 0.04) ** 2)  # large negative acausal peak
    strf = merge_strf(_srf(), trf)
    entry, = _make(_table(strf, rf_time=rf_time, params=dict(method='peak'), _max_dt_future=0.))
    assert entry['polarity'] == 1
    assert np.all(rf_time[entry['trf_peak_idxs']] <= 0)

    # Without the limit the acausal peak is the latest peak.
    entry, = _make(_table(strf, rf_time=rf_time, params=dict(method='peak')))
    assert entry['polarity'] == -1
    assert rf_time[entry['trf_peak_idxs'][-1]] > 0


def test_make_rf_time_from_params_table():
    """RF tables without rf_time (e.g. RfGlm) take it from their params table."""
    strf = merge_strf(_srf(), _trf())
    table = _table(strf, rf_row=dict(rf=strf), params_rf_time=RF_TIME)
    np.testing.assert_array_equal(table.fetch1_rf_time(dict(roi_id=1)), RF_TIME)
    entry, = _make(table)
    np.testing.assert_allclose(RF_TIME[entry['trf_peak_idxs']], [-0.5, -0.2], atol=0.03)


def test_make_npeaks_max_keeps_latest_peaks():
    entry, = _make(_table(merge_strf(_srf(), _trf()), params=dict(npeaks_max=1)))
    assert len(entry['trf_peak_idxs']) == 1
    assert RF_TIME[entry['trf_peak_idxs'][0]] == pytest.approx(-0.2, abs=0.03)


def test_make_all_zero_strf_has_no_polarity():
    entry, = _make(_table(np.zeros((20, 8, 12))))
    assert entry['polarity'] == 0
    assert len(entry['trf_peak_idxs']) == 0
    assert np.all(entry['srf'] == 0)


def _color_strf():
    """(time, y, x, color): ON colour 0 at (2, 9), OFF colour 1 at (5, 3)."""
    return np.stack([merge_strf(_srf(), _trf()), -0.5 * merge_strf(_srf(5, 3), _trf())], axis=-1)


def test_make_multicolor_rf_one_row_per_color():
    strf = _color_strf()
    entries = _make(_table(strf))
    assert [e['color_idx'] for e in entries] == [0, 1]
    for c, (y0, x0, sign) in enumerate([(2, 9, 1), (5, 3, -1)]):
        entry = entries[c]
        assert entry['srf'].shape == (8, 12)
        assert np.unravel_index(np.argmax(np.abs(entry['srf'])), (8, 12)) == (y0, x0)
        assert np.sign(entry['srf'][y0, x0]) == sign
        np.testing.assert_allclose(merge_strf(entry['srf'], entry['trf']), strf[..., c], atol=1e-5)


def test_make_single_color_rf_with_color_params_keeps_key_color():
    entry, = _make(_table(merge_strf(_srf(), _trf())), key=dict(roi_id=1, split_rf_params_id=1, color_idx=2))
    assert entry['color_idx'] == 2


@pytest.mark.xfail(strict=True, reason="BUG: with per-colour params (color_idx in key), make splits and inserts "
                                       "every colour of the RF with the params of one colour, not only key's colour")
def test_make_multicolor_rf_with_color_params_inserts_key_color_only():
    strf = _color_strf()
    params = FilterRel(rows=[{**PARAMS, 'color_idx': 0, 'upsample_srf_scale': 0},
                             {**PARAMS, 'color_idx': 1, 'upsample_srf_scale': 2}])
    table = _table(strf)
    table.split_rf_params_table = params
    entries = _make(table, key=dict(roi_id=1, split_rf_params_id=1, color_idx=1))
    entry, = entries
    assert entry['color_idx'] == 1
    assert entry['srf'].shape == (16, 24)  # params of colour 1
    assert np.sign(entry['srf'][10, 6]) == -1  # sRF of colour 1


# --- plots ---

def test_plot1_smoke():
    strf = merge_strf(_srf(), _trf())
    table = _table(strf)
    entry, = _make(table)
    rel = FakeRel(dict(entry), primary_key=['roi_id', 'split_rf_params_id'])
    fake = make_fake(SplitRFTemplate, ['plot1', 'fetch1_rf_time'], rf_table=table.rf_table)
    fake.primary_key = rel.primary_key
    fake.__class__.__and__ = lambda self, other: rel
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fake.plot1(key=dict(roi_id=1, split_rf_params_id=1, other=3))
    assert len(plt.gcf().axes) >= 2
    plt.close('all')


@pytest.mark.parametrize('sort', [False, True])
def test_plot_smoke(sort):
    rows = [dict(roi_id=i, trf=_trf()[:20 - i]) for i in range(3)]
    rel = FakeRel(rows=rows)
    fake = make_fake(SplitRFTemplate, ['plot'])
    fake.__class__.__and__ = lambda self, other: rel
    fake.plot(sort=sort)
    plt.close('all')
