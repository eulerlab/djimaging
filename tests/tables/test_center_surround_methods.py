"""CenterSurroundParamsTemplate / CenterSurroundTemplate methods not covered by test_center_surround.py:
add_default, key_source, input validation of make, npeaks_max, NaN kernels and the plots (fake relations, no database).
"""
import matplotlib

matplotlib.use('Agg')

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

from djimaging.tables.color_flicker.center_surround import CenterSurroundParamsTemplate, \
    CenterSurroundTemplate  # noqa: E402
from tests.tables._fake_dj import FakeRel, make_fake  # noqa: E402
from tests.tables.test_center_surround import RF_TIME, _cs_table, _gauss, _make  # noqa: E402

METRICS = ['polarity_idx', 'transience_idx', 'half_amp_width', 'main_peak_lag']


# ---------------------------------------------------------------- params

class _InsertKwargsRecorder:
    def __init__(self):
        self.calls = []

    def insert1(self, row, **kwargs):
        self.calls.append((dict(row), kwargs))


def _params_table():
    fake = make_fake(CenterSurroundParamsTemplate, ['add_default'])
    recorder = _InsertKwargsRecorder()
    fake.insert1 = recorder.insert1
    return fake, recorder


def test_params_add_default():
    table, recorder = _params_table()
    table.add_default()
    assert recorder.calls == [(dict(cs_params_id=1, peak_nstd=1, npeaks_max=0), dict(skip_duplicates=False))]


def test_params_add_default_overrides_and_skip_duplicates():
    table, recorder = _params_table()
    table.add_default(skip_duplicates=True, cs_params_id=2, npeaks_max=3)
    assert recorder.calls == [(dict(cs_params_id=2, peak_nstd=1, npeaks_max=3), dict(skip_duplicates=True))]


# ---------------------------------------------------------------- key_source

class _Proj:
    def __init__(self, name):
        self.name = name

    def proj(self):
        return self

    def __mul__(self, other):
        return (self.name, other.name)


def test_key_source_is_product_of_rf_and_params():
    key_source = vars(CenterSurroundTemplate)['key_source'].fget
    fake = make_fake(CenterSurroundTemplate, [], color_rf_table=_Proj('rf'), cs_params_table=_Proj('params'))
    assert key_source(fake) == ('rf', 'params')


def test_key_source_none_while_tables_unbound():
    key_source = vars(CenterSurroundTemplate)['key_source'].fget
    assert key_source(make_fake(CenterSurroundTemplate, [], color_rf_table=None, cs_params_table=None)) is None


# ---------------------------------------------------------------- make

def test_make_npeaks_max_keeps_latest_peak():
    """npeaks_max=1 keeps only the peak closest to t=0: its polarity decides, here the Off peak at -0.1 s."""
    kernel = 0.5 * _gauss(-0.3) - _gauss(-0.1)
    entry = _make(_cs_table(np.stack([kernel, -kernel], axis=1), npeaks_max=1))
    assert entry['c_polarity_idx'] == -1
    assert entry['s_polarity_idx'] == 1
    assert entry['c_main_peak_lag'] == pytest.approx(0.1, abs=2e-3)
    assert entry['s_main_peak_lag'] == pytest.approx(0.1, abs=2e-3)


def test_make_nan_kernel_gets_sentinels_other_kernel_unaffected():
    center = _gauss(-0.1)
    surround = -_gauss(-0.15)
    center_nan = center.copy()
    center_nan[5] = np.nan
    entry = _make(_cs_table(np.stack([center_nan, surround], axis=1)))
    assert entry['c_polarity_idx'] == 0
    for name in METRICS[1:]:
        assert entry[f'c_{name}'] == -1.
    assert entry['s_polarity_idx'] == -1
    assert entry['s_main_peak_lag'] == pytest.approx(0.15, abs=2e-3)


def test_make_values_are_finite_floats():
    entry = _make(_cs_table(np.stack([_gauss(-0.1), -_gauss(-0.2)], axis=1)))
    for prefix in ['c', 's']:
        for name in METRICS:
            value = entry[f'{prefix}_{name}']
            assert np.ndim(value) == 0
            assert np.isfinite(float(value))


@pytest.mark.xfail(strict=True, reason="BUG: an rf stored as (center/surround x time) passes the 2d check and "
                                       "silently yields -1 sentinels")
def test_make_rejects_transposed_rf():
    rf = np.stack([_gauss(-0.1), -_gauss(-0.15)], axis=0)  # (2, time) instead of (time, 2)
    table = _cs_table(rf)
    with pytest.raises(ValueError):
        table.make(dict(roi_id=1, cs_params_id=1))
    assert table.inserted == []


# ---------------------------------------------------------------- plots

def _stored_rows(n=3):
    rows = []
    for i in range(n):
        row = dict(roi_id=i, cs_params_id=1)
        for prefix in ['c', 's']:
            row.update({f'{prefix}_polarity_idx': 1., f'{prefix}_transience_idx': 0.1 * i,
                        f'{prefix}_half_amp_width': 0.07, f'{prefix}_main_peak_lag': 0.1})
        rows.append(row)
    return rows


@pytest.mark.xfail(strict=True, reason="BUG: plot() fetches 'transience_idx' etc., but the table only has "
                                       "c_/s_ prefixed columns")
def test_plot_histograms_of_stored_columns():
    table = make_fake(CenterSurroundTemplate, ['plot'])
    table.to_arrays = FakeRel(rows=_stored_rows()).to_arrays
    fig, axs = table.plot()
    assert len(axs) == 3
    assert all(len(ax.patches) > 0 for ax in axs)
    plt.close(fig)


def test_plot1_marks_main_peaks_of_center_and_surround():
    center = _gauss(-0.1)
    surround = -0.5 * _gauss(-0.2)
    table = _cs_table(np.stack([center, surround], axis=1))
    entry = _make(table)
    stored = FakeRel(entry)

    class _Self:
        primary_key = ['roi_id', 'cs_params_id']
        _max_dt_future = np.inf

        def __and__(self, key):
            return stored

    fake_self = _Self()
    fake_self.fetch1_rf_time = table.fetch1_rf_time
    fake_self.color_rf_table = table.color_rf_table
    fake_self.cs_params_table = table.cs_params_table

    fig, axs = vars(CenterSurroundTemplate)['plot1'](fake_self, key=dict(roi_id=1, cs_params_id=1, other=2))
    for ax, prefix in zip(axs, ['c', 's']):
        xs = [line.get_xdata()[0] for line in ax.lines if line.get_label() == 'main_peak']
        assert xs == [pytest.approx(-entry[f'{prefix}_main_peak_lag'])]
        assert -entry[f'{prefix}_main_peak_lag'] >= RF_TIME[0]
    assert 'polarity=1.0' in axs[0].get_title(loc='left')
    assert 'polarity=-1.0' in axs[1].get_title(loc='left')
    plt.close(fig)
