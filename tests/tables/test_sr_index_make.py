"""SrIndexTemplate methods and the SR index helpers on synthetic stacks (fake relations, no database).

The main path of ``make`` and the known values of ``compute_sr_idxs`` are tested in ``test_center_surround.py``.
"""
import matplotlib
import numpy as np
import pytest

from djimaging.tables.misc import sr_index
from djimaging.tables.misc.sr_index import SrIndexTemplate, compute_sr_idxs, plot_roi_sr_idxs, plot_stack_sr_idxs
from tests.tables._fake_dj import FakeRel, make_fake

matplotlib.use('Agg')

KEY = dict(field='f1', stim_name='gChirp')


def _sr_stack(nx=32, ny=20, nt=10, npixartifact=3, bg=1., artifact=11., roi_values=(6., 3.5)):
    stack = np.full((nx, ny, nt), bg)
    stack[:npixartifact] = artifact
    roi_mask = np.zeros((nx, ny), dtype=int)
    roi_mask[10:14, 5:9] = 1
    roi_mask[20:23, 10:15] = 2
    stack[roi_mask == 1] = roi_values[0]
    stack[roi_mask == 2] = roi_values[1]
    return stack, roi_mask


@pytest.fixture
def no_show(monkeypatch):
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda *a, **k: None)
    yield
    plt.close('all')


def _sr_table(monkeypatch, stack, roi_mask, triggertimes, raw_params_row=None, ntrigger_rep=1, ch0_stack=None):
    calls = []

    def load_stacks(filepath, from_raw_data, ch_names):
        calls.append(dict(filepath=filepath, from_raw_data=from_raw_data, ch_names=ch_names))
        return {'wDataCh1': stack, 'wDataCh0': stack if ch0_stack is None else ch0_stack}, dict()

    monkeypatch.setattr(sr_index.read_utils, 'load_stacks', load_stacks)
    presentation = FakeRel(dict(triggertimes=triggertimes, h5_path='rec.h5', npixartifact=3), filepath='h5_path',
                           ScanInfo=FakeRel(dict(scan_frequency=10.)))
    table = make_fake(SrIndexTemplate, ['make', 'fetch_and_compute', 'plot1'], presentation_table=presentation,
                      roimask_table=FakeRel(dict(roi_mask=roi_mask)),
                      stimulus_table=FakeRel(dict(ntrigger_rep=ntrigger_rep)),
                      raw_params_table=FakeRel(dict(from_raw_data=False) if raw_params_row is None else raw_params_row),
                      roi_table=FakeRel(rows=[dict(roi_id=1), dict(roi_id=2)]))
    return table, calls


def _stack_with_signal_in(idx_a, idx_b, nt=300):
    """ROIs and light artifact only in frames [idx_a, idx_b); everything else is background."""
    stack, roi_mask = _sr_stack(nt=nt)
    outside = np.ones(nt, dtype=bool)
    outside[idx_a:idx_b] = False
    stack[roi_mask > 0, :] = np.where(outside, 1., stack[roi_mask > 0, :])
    stack[:3, :, outside] = 1.
    return stack, roi_mask


# fetch_and_compute / make

@pytest.mark.parametrize('triggertimes', [np.array([]), None], ids=['empty', 'none'])
def test_make_without_triggertimes_uses_first_100_frames(monkeypatch, triggertimes):
    stack, roi_mask = _stack_with_signal_in(0, 100)
    table, _ = _sr_table(monkeypatch, stack, roi_mask, triggertimes=triggertimes)
    table.make(dict(KEY))
    assert [r['roi_id'] for r in table.inserted] == [1, 2]
    np.testing.assert_allclose([r['sr_idx'] for r in table.inserted], [0.5, 0.25])


def test_make_too_few_triggers_falls_back_to_first_100_frames(monkeypatch):
    # triggertimes[ntrigger_rep] does not exist -> fallback window, not a crash
    stack, roi_mask = _stack_with_signal_in(0, 100)
    table, _ = _sr_table(monkeypatch, stack, roi_mask, triggertimes=np.array([20.]), ntrigger_rep=1)
    table.make(dict(KEY))
    np.testing.assert_allclose([r['sr_idx'] for r in table.inserted], [0.5, 0.25])


def test_make_window_ends_after_first_repetition(monkeypatch):
    # ntrigger_rep=2: window is triggertimes[0] .. triggertimes[2] (first repetition)
    stack, roi_mask = _stack_with_signal_in(100, 160)
    table, _ = _sr_table(monkeypatch, stack, roi_mask, triggertimes=np.array([10., 13., 16., 19.]), ntrigger_rep=2)
    table.make(dict(KEY))
    np.testing.assert_allclose([r['sr_idx'] for r in table.inserted], [0.5, 0.25])


def test_fetch_and_compute_reads_only_ch1_and_raw_flag(monkeypatch):
    stack, roi_mask = _sr_stack(nt=300)
    table, calls = _sr_table(monkeypatch, stack, roi_mask, triggertimes=np.array([0., 10.]),
                             raw_params_row=dict(from_raw_data=True))
    roi_ids, sr_idxs = table.fetch_and_compute(dict(KEY))
    assert calls == [dict(filepath='rec.h5', from_raw_data=True, ch_names=('wDataCh1',))]
    np.testing.assert_array_equal(roi_ids, [1, 2])
    np.testing.assert_allclose(sr_idxs, [0.5, 0.25])
    assert table.inserted == []


def test_fetch_and_compute_without_from_raw_data_defaults_to_false(monkeypatch):
    stack, roi_mask = _sr_stack(nt=300)
    table, calls = _sr_table(monkeypatch, stack, roi_mask, triggertimes=np.array([0., 10.]),
                             raw_params_row=dict(other=1))
    table.fetch_and_compute(dict(KEY))
    assert calls[0]['from_raw_data'] is False


def test_fetch_and_compute_plot_loads_both_channels(monkeypatch, no_show):
    stack, roi_mask = _sr_stack(nt=300)
    table, calls = _sr_table(monkeypatch, stack, roi_mask, triggertimes=np.array([0., 10.]))
    roi_ids, sr_idxs = table.fetch_and_compute(dict(KEY), plot=True, plot_sr_threshold=0.4)
    assert calls[0]['ch_names'] == ('wDataCh0', 'wDataCh1')
    np.testing.assert_allclose(sr_idxs, [0.5, 0.25])
    import matplotlib.pyplot as plt
    assert len(plt.get_fignums()) == 2


def test_plot1_resolves_key_from_key_source(monkeypatch, no_show):
    stack, roi_mask = _sr_stack(nt=300)
    table, calls = _sr_table(monkeypatch, stack, roi_mask, triggertimes=np.array([0., 10.]))
    table.key_source = 'KS'
    seen = []

    def get_primary_key(table, key):
        seen.append((table, key))
        return dict(KEY)

    monkeypatch.setattr(sr_index, 'get_primary_key', get_primary_key)
    table.plot1(dict(field='f1'), sr_threshold=0.3)
    assert seen == [('KS', dict(field='f1'))]
    assert calls[0]['ch_names'] == ('wDataCh0', 'wDataCh1')


# key_source

class _OpRel:
    """Records the relational operations applied to it."""

    def __init__(self, expr):
        self.expr = expr

    def proj(self):
        return _OpRel(f'{self.expr}.proj()')

    def __and__(self, other):
        other = other.expr if isinstance(other, _OpRel) else repr(other)
        return _OpRel(f'({self.expr} & {other})')

    def __mul__(self, other):
        return _OpRel(f'({self.expr} * {other.expr})')


def test_key_source_restricts_to_stim_name():
    table = make_fake(SrIndexTemplate, ['key_source'], _stim_name='gChirp',
                      presentation_table=_OpRel('P'), roi_table=_OpRel('R'), roimask_table=_OpRel('M'))
    assert table.key_source.expr == "(((P.proj() & R.proj()) * M.proj()) & \"stim_name='gChirp'\")"


def test_key_source_unbound_tables_is_none():
    table = make_fake(SrIndexTemplate, ['key_source'], _stim_name='gChirp')
    assert table.key_source is None


# compute_sr_idxs edge cases

def test_compute_sr_idxs_ub_is_99th_percentile_of_artifact_over_time():
    # Light artifact present in 50 of 100 frames: the 99th percentile picks the artifact level
    stack, roi_mask = _sr_stack(nt=100)
    stack[:3, :, :50] = 1.
    sr_idxs, _, _, lb, ub = compute_sr_idxs(stack, np.array([1, 2]), roi_mask, npixartifact=3)
    assert lb == pytest.approx(1.)
    assert ub == pytest.approx(11.)
    np.testing.assert_allclose(sr_idxs, [0.5, 0.25])


def test_compute_sr_idxs_ub_is_median_over_artifact_line():
    # A few outlier pixels on the artifact line do not change ub
    stack, roi_mask = _sr_stack()
    stack[0, :3, :] = 1000.
    ub = compute_sr_idxs(stack, np.array([1, 2]), roi_mask, npixartifact=3)[4]
    assert ub == pytest.approx(11.)


def test_compute_sr_idxs_lb_ignores_artifact_rows():
    stack, roi_mask = _sr_stack()
    stack[:3, :, :] = 11.
    stack[1, 0, :] = -50.  # inside the artifact rows: must not set the background
    lb = compute_sr_idxs(stack, np.array([1, 2]), roi_mask, npixartifact=3)[3]
    assert lb == pytest.approx(1.)


def test_compute_sr_idxs_integer_stack():
    stack, roi_mask = _sr_stack(roi_values=(6., 4.))
    sr_idxs = compute_sr_idxs(stack.astype(np.int16), np.array([1, 2]), roi_mask, npixartifact=3)[0]
    np.testing.assert_allclose(sr_idxs, [0.5, 0.3])


def test_compute_sr_idxs_roi_mean_over_time_and_pixels():
    stack, roi_mask = _sr_stack(nt=4)
    stack[roi_mask == 1] = np.array([2., 4., 6., 8.])  # time-mean 5
    _, roi_avgs, roi_means, _, _ = compute_sr_idxs(stack, np.array([1]), roi_mask, npixartifact=3)
    np.testing.assert_allclose(roi_avgs[0], 5.)
    assert roi_means[0] == pytest.approx(5.)


def test_compute_sr_idxs_single_roi_and_order_follows_roi_ids():
    stack, roi_mask = _sr_stack()
    sr_idxs = compute_sr_idxs(stack, np.array([2, 1]), roi_mask, npixartifact=3)[0]
    np.testing.assert_allclose(sr_idxs, [0.25, 0.5])
    sr_one = compute_sr_idxs(stack, np.array([2]), roi_mask, npixartifact=3)[0]
    np.testing.assert_allclose(sr_one, [0.25])


# plotting helpers

def test_plot_stack_sr_idxs_maps_sr_index_per_roi(no_show):
    import matplotlib.pyplot as plt
    stack, roi_mask = _sr_stack()
    avg = stack.mean(axis=2)
    plot_stack_sr_idxs(avg, avg, roi_mask, np.array([1, 2]), np.array([0.7, 0.2]), sr_threshold=0.5)
    fig = plt.gcf()
    sr_map = np.asarray(fig.axes[3].images[0].get_array()).T  # displayed transposed
    assert np.all(sr_map[roi_mask == 1] == 0.7)
    assert np.all(sr_map[roi_mask == 2] == 0.2)
    assert np.all(np.isnan(np.asarray(fig.axes[3].images[0].get_array().filled(np.nan)).T[roi_mask == 0]))
    # ROI 1 is above threshold: contour drawn on both overlay panels
    assert len(fig.axes[4].collections) > 0 and len(fig.axes[5].collections) > 0


def test_plot_stack_sr_idxs_no_sr_cells_and_nan(no_show):
    import matplotlib.pyplot as plt
    stack, roi_mask = _sr_stack()
    avg = stack.mean(axis=2)
    igor_mask = np.where(roi_mask > 0, -roi_mask, 1)
    plot_stack_sr_idxs(avg, avg, igor_mask, np.array([1, 2]), np.array([np.nan, 0.2]), sr_threshold=0.5)
    fig = plt.gcf()
    assert len(fig.axes[4].collections) == 0 and len(fig.axes[5].collections) == 0


def test_plot_roi_sr_idxs(no_show):
    import matplotlib.pyplot as plt
    plot_roi_sr_idxs(np.array([1, 2, 3]), [np.array([1., 2.]), np.array([3.]), np.array([])],
                     np.array([0.1, 0.5, np.nan]), lb=1., ub=11.)
    fig = plt.gcf()
    ax, ax2 = fig.axes
    assert [line.get_ydata()[0] for line in ax.lines if line.get_label() in ('lb', 'ub')] == [1., 11.]
    np.testing.assert_allclose(ax2.lines[0].get_ydata(), [0.1, 0.5, np.nan])
