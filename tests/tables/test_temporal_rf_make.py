"""TempRFPropertiesTemplate on synthetic tRFs with known peak time, width and transience (fake relations, no database).

The tRF computations themselves are tested in tests/utils/test_temporal_rf_utils.py; here the table glue is tested:
fetching, the max_dt_future check, the -1 sentinels, sign handling and insertable values.
"""
import matplotlib
import numpy as np
import pytest

from djimaging.tables.receptivefield.temporal_rf import TempRFPropertiesTemplate
from djimaging.utils.receptive_fields.temporal_rf_utils import compute_polarity_and_peak_idxs
from tests.tables._fake_dj import FakeRel, make_fake

matplotlib.use('Agg')

METHODS = ['make', 'fetch1_rf_time', 'plot', 'plot1']
ATTRS = ['rel_weight_baseline', 'transience_idx', 'half_amp_width', 'main_peak_lag']
FWHM_FACTOR = 2 * np.sqrt(2 * np.log(2))


def _rf_time(t_start=-1., t_end=0., dt=0.05):
    return np.round(np.arange(t_start, t_end + dt / 2, dt), 10)


def _gauss(t, mu, s):
    return np.exp(-0.5 * ((t - mu) / s) ** 2)


def _biphasic(t, sign=1., t_main=-0.1, s_main=0.03, pre_amp=0.5, t_pre=-0.25, s_pre=0.05):
    return sign * (_gauss(t, t_main, s_main) - pre_amp * _gauss(t, t_pre, s_pre))


def _table(rf_time, trf, peak_idxs=None, max_dt_future=None, rf_row=None, **attrs):
    if peak_idxs is None:
        _, peak_idxs = compute_polarity_and_peak_idxs(trf, rf_time=rf_time)
    table = make_fake(
        TempRFPropertiesTemplate, METHODS,
        rf_table=FakeRel(rf_row if rf_row is not None else dict(rf_time=rf_time)),
        split_rf_table=FakeRel(dict(trf=trf.astype(np.float32), trf_peak_idxs=np.asarray(peak_idxs))),
        _max_dt_future=TempRFPropertiesTemplate._max_dt_future if max_dt_future is None else max_dt_future,
        _dt_baseline=TempRFPropertiesTemplate._dt_baseline, **attrs)
    return table


def _make(rf_time, trf, key=None, **kwargs):
    table = _table(rf_time, trf, **kwargs)
    key = dict(roi_id=1) if key is None else key
    key_before = dict(key)
    table.make(key)
    assert key == key_before
    entry, = table.inserted
    return table, entry


# --- Definition / key source ---

def test_definition():
    definition = vars(TempRFPropertiesTemplate)['definition'].fget(None)
    assert '-> self.split_rf_table' in definition
    for attr in ATTRS:
        assert attr in definition


class _Proj:
    def proj(self):
        return 'split_proj'


def test_key_source():
    key_source = vars(TempRFPropertiesTemplate)['key_source'].fget
    assert key_source(make_fake(TempRFPropertiesTemplate, [], split_rf_table=_Proj())) == 'split_proj'
    assert key_source(make_fake(TempRFPropertiesTemplate, [], split_rf_table=None)) is None


def test_fetch1_rf_time_from_rf_table_and_model_dict():
    rf_time = _rf_time()
    assert np.array_equal(_table(rf_time, _biphasic(rf_time)).fetch1_rf_time(dict(roi_id=1)), rf_time)
    table = _table(rf_time, _biphasic(rf_time), rf_row=dict(model_dict=dict(rf_time=rf_time)))
    assert np.array_equal(table.fetch1_rf_time(dict(roi_id=1)), rf_time)


# --- make ---

@pytest.mark.parametrize('sign', [1., -1.])
def test_make_biphasic_known_values(sign):
    """ON and OFF tRFs (OFF = sign flipped, as for non-SVD split methods) give the same properties."""
    rf_time = _rf_time()
    _, entry = _make(rf_time, _biphasic(rf_time, sign=sign))
    assert entry['roi_id'] == 1
    assert entry['main_peak_lag'] == pytest.approx(0.1, abs=1e-3)  # lag in s, positive for past peaks
    assert entry['half_amp_width'] == pytest.approx(FWHM_FACTOR * 0.03, rel=0.02)
    assert entry['transience_idx'] == pytest.approx(2 * 0.5 / 1.5, rel=0.01)
    assert 0 <= entry['rel_weight_baseline'] < 1e-6  # nothing in the first 0.2 s


def test_make_monophasic_is_sustained():
    rf_time = _rf_time()
    _, entry = _make(rf_time, _gauss(rf_time, -0.15, 0.04))
    assert entry['transience_idx'] == 0.
    assert entry['main_peak_lag'] == pytest.approx(0.15, abs=1e-3)
    assert entry['half_amp_width'] == pytest.approx(FWHM_FACTOR * 0.04, rel=0.02)


def test_make_values_are_insertable_floats():
    rf_time = _rf_time()
    _, entry = _make(rf_time, _biphasic(rf_time))
    for attr in ATTRS:
        value = entry[attr]
        assert np.ndim(value) == 0
        assert isinstance(float(value), float) and np.isfinite(value)


def test_make_keeps_color_idx_of_key():
    rf_time = _rf_time()
    _, entry = _make(rf_time, _biphasic(rf_time), key=dict(roi_id=3, color_idx=1, split_rf_params_id=2))
    assert {k: entry[k] for k in ['roi_id', 'color_idx', 'split_rf_params_id']} == dict(
        roi_id=3, color_idx=1, split_rf_params_id=2)


def test_make_unequal_time_spacing():
    rf_time = np.sort(np.r_[np.linspace(-1., -0.3, 8), np.linspace(-0.28, 0., 15)])
    _, entry = _make(rf_time, _biphasic(rf_time))
    assert entry['main_peak_lag'] == pytest.approx(0.1, abs=2e-3)
    assert entry['half_amp_width'] == pytest.approx(FWHM_FACTOR * 0.03, rel=0.05)


def test_make_with_future_lags_ignores_them_for_baseline():
    """Positive rf_time (acausal lags) are allowed; the baseline is taken from the earliest lags."""
    rf_time = _rf_time(-1., 0.3)
    trf = _biphasic(rf_time) + 0.2 * _gauss(rf_time, -0.95, 0.05)
    _, entry = _make(rf_time, trf)
    assert entry['main_peak_lag'] == pytest.approx(0.1, abs=1e-3)
    baseline = rf_time <= -0.8
    expected = np.sum(np.abs(trf[baseline])) / np.sum(np.abs(trf))
    assert entry['rel_weight_baseline'] == pytest.approx(expected, rel=1e-5)
    assert 0.05 < entry['rel_weight_baseline'] < 0.5


def test_make_baseline_window_scales_with_dt_baseline():
    rf_time = _rf_time()
    trf = np.ones_like(rf_time)
    table = _table(rf_time, trf, peak_idxs=np.array([], dtype=int))
    table._dt_baseline = 0.5
    table.make(dict(roi_id=1))
    assert table.inserted[0]['rel_weight_baseline'] == pytest.approx(11 / 21)


def test_make_peak_in_future_raises():
    rf_time = _rf_time(-1., 0.3)
    trf = _gauss(rf_time, 0.1, 0.03) - 0.5 * _gauss(rf_time, -0.2, 0.05)
    table = _table(rf_time, trf, max_dt_future=0.)
    with pytest.raises(ValueError, match='max_dt_future'):
        table.make(dict(roi_id=1))
    assert table.inserted == []


def test_make_peak_within_max_dt_future_ok():
    rf_time = _rf_time(-1., 0.3)
    _, entry = _make(rf_time, _biphasic(rf_time), max_dt_future=0.)
    assert entry['main_peak_lag'] == pytest.approx(0.1, abs=1e-3)


def test_make_no_peaks_gives_sentinels():
    rf_time = _rf_time()
    trf = _biphasic(rf_time)
    _, entry = _make(rf_time, trf, peak_idxs=np.array([], dtype=int))
    assert entry['transience_idx'] == -1.
    assert entry['half_amp_width'] == -1.
    assert entry['main_peak_lag'] == -1.
    assert np.isfinite(entry['rel_weight_baseline'])


def test_make_plot_smoke():
    rf_time = _rf_time()
    table = _table(rf_time, _biphasic(rf_time))
    table.make(dict(roi_id=1), plot=True)
    matplotlib.pyplot.close('all')
    assert len(table.inserted) == 1


# --- plots ---

def test_plot_histograms():
    rf_time = _rf_time()
    table = _table(rf_time, _biphasic(rf_time))
    rows = [dict(roi_id=i, rel_weight_baseline=0.1 * i, transience_idx=0.5, half_amp_width=0.07,
                 main_peak_lag=0.1) for i in range(3)]
    table.to_arrays = FakeRel(rows=rows).to_arrays
    fig, axs = table.plot()
    assert [ax.get_title() for ax in axs] == ATTRS
    matplotlib.pyplot.close(fig)


def test_plot1_marks_main_peak_at_negative_lag():
    rf_time = _rf_time()
    trf = _biphasic(rf_time)
    table = _table(rf_time, trf)
    table.make(dict(roi_id=1))
    entry = table.inserted[0]

    split_rf_table = table.split_rf_table
    stored = FakeRel(entry)

    class _Self:
        primary_key = ['roi_id']

        def __and__(self, key):
            return stored

    plot1 = vars(TempRFPropertiesTemplate)['plot1']
    fake_self = _Self()
    fake_self.fetch1_rf_time = table.fetch1_rf_time
    fake_self.split_rf_table = split_rf_table
    fig, ax = plot1(fake_self, key=dict(roi_id=1, other=2))
    xs = [line.get_xdata()[0] for line in ax.lines if line.get_label() == 'main_peak']
    assert xs == [pytest.approx(-entry['main_peak_lag'])]
    matplotlib.pyplot.close(fig)


@pytest.mark.xfail(strict=True, reason="BUG: main_peak_lag takes the extremum of a +-0.1 s window, not of the main peak")
def test_make_main_peak_lag_of_double_peaked_trf_is_lag_of_main_peak():
    """Main peak = latest of the two largest peaks (-0.08 s); an earlier, larger same-sign peak 70 ms before
    must not be returned as its lag."""
    rf_time = _rf_time(dt=0.01)
    trf = _gauss(rf_time, -0.15, 0.02) + 0.9 * _gauss(rf_time, -0.08, 0.02)
    _, entry = _make(rf_time, trf)
    assert entry['main_peak_lag'] == pytest.approx(0.08, abs=2e-3)


@pytest.mark.xfail(strict=True, reason="BUG: main_peak_lag can come from spline extrapolation beyond rf_time")
def test_make_main_peak_lag_not_extrapolated_beyond_last_lag():
    """A high last sample (t=0) next to the main peak must not move the lag into the extrapolated future."""
    rf_time = np.linspace(-1., 0., 31)
    trf = _gauss(rf_time, -1 / 15, 0.02)
    trf[-1] = 0.9
    _, entry = _make(rf_time, trf, peak_idxs=np.array([28]))
    assert entry['main_peak_lag'] == pytest.approx(1 / 15, abs=2e-3)
