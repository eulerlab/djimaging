"""IplBordersTemplate / RoiIplDepthTemplate on synthetic fields (fake relations, no database)."""
import matplotlib
import numpy as np
import pytest

from djimaging.tables.ipl import ipl
from djimaging.tables.ipl.ipl import IplBordersTemplate, RoiIplDepthTemplate, get_line, plot_field_and_fit
from tests.tables._fake_dj import FakeRel, InsertRecorder, KeyedRel, make_fake

matplotlib.use('Agg')

KEY = dict(experimenter='x', date='2024-01-01', exp_num=1, field='d1')


def _mask(nx, ny, centers):
    """ROI mask (x, y) with single-pixel ROIs; ROI ``i + 1`` is at ``centers[i]`` (negative ids as in ScanM)."""
    mask = np.zeros((nx, ny), dtype=int)
    for i, (x, y) in enumerate(centers):
        mask[x, y] = -(i + 1)
    return mask


def _depth_table(left, right, thick, mask, roi_ids=None):
    if roi_ids is None:
        roi_ids = sorted(set(-np.unique(mask[mask < 0])))
    return make_fake(RoiIplDepthTemplate, ['make'],
                     ipl_border_table=FakeRel(dict(left=left, right=right, thick=thick)),
                     roimask_table=FakeRel(dict(roi_mask=mask)),
                     roi_table=FakeRel(rows=[dict(roi_id=int(r)) for r in roi_ids]))


def _depths(table):
    return {row['roi_id']: row['ipl_depth'] for row in table.inserted}


# get_line

def test_get_line_two_points():
    m, c = get_line([(0, 10), (63, 20)])
    assert np.isclose(m, 10 / 63) and np.isclose(c, 10)


def test_get_line_least_squares_through_collinear_points():
    m, c = get_line([(0, 1), (1, 3), (2, 5), (3, 7)])
    assert np.isclose(m, 2) and np.isclose(c, 1)


def test_get_line_horizontal():
    m, c = get_line([(0, 5), (9, 5)])
    assert np.isclose(m, 0) and np.isclose(c, 5)


# RoiIplDepthTemplate.make

def test_make_flat_borders_gcl_zero_inl_one():
    mask = _mask(16, 64, [(3, 10), (5, 30), (8, 20), (10, 5), (12, 40)])
    table = _depth_table(left=10, right=10, thick=20, mask=mask)
    table.make(dict(KEY))
    depths = _depths(table)
    assert depths[1] == pytest.approx(0.0)  # on the GCL border
    assert depths[2] == pytest.approx(1.0)  # on the INL border
    assert depths[3] == pytest.approx(0.5)
    assert depths[4] == pytest.approx(-0.25)  # above the GCL border (in the GCL)
    assert depths[5] == pytest.approx(1.5)  # beyond the INL border
    assert all({k: row[k] for k in KEY} == KEY for row in table.inserted)


def test_make_tilted_border_interpolates_between_left_and_right_edges():
    nx = 33
    # left border at x=0 is 10, right border at x=nx-1 is 26 -> border at x=16 is 18
    mask = _mask(nx, 64, [(0, 10), (nx - 1, 26), (16, 18), (16, 28), (nx - 1, 46)])
    table = _depth_table(left=10, right=26, thick=20, mask=mask)
    table.make(dict(KEY))
    depths = _depths(table)
    assert depths[1] == pytest.approx(0.0)
    assert depths[2] == pytest.approx(0.0)
    assert depths[3] == pytest.approx(0.0)
    assert depths[4] == pytest.approx(0.5)
    assert depths[5] == pytest.approx(1.0)


def test_make_non_square_field_uses_field_width_for_right_border():
    nx, ny = 32, 64
    mask = _mask(nx, ny, [(nx - 1, 40)])
    table = _depth_table(left=0, right=40, thick=10, mask=mask)
    table.make(dict(KEY))
    assert _depths(table)[1] == pytest.approx(0.0)


def test_make_uses_roi_center_of_mass_and_keeps_roi_ids():
    mask = np.zeros((10, 40), dtype=int)
    mask[4:7, 10:13] = -7  # center (5, 11)
    mask[2, 30] = -3
    table = _depth_table(left=1, right=1, thick=10, mask=mask, roi_ids=[7, 3])
    table.make(dict(KEY))
    depths = _depths(table)
    assert set(depths) == {7, 3}
    assert depths[7] == pytest.approx(1.0)
    assert depths[3] == pytest.approx(2.9)


def test_make_without_rois_inserts_nothing():
    table = _depth_table(left=1, right=1, thick=10, mask=np.zeros((8, 8), dtype=int), roi_ids=[])
    table.make(dict(KEY))
    assert table.inserted == []


def test_make_raises_for_roi_missing_from_mask():
    table = _depth_table(left=1, right=1, thick=10, mask=_mask(8, 8, [(1, 1)]), roi_ids=[1, 2])
    with pytest.raises(ValueError):
        table.make(dict(KEY))


# key sources

def test_depth_key_source_falls_back_to_none_without_bound_tables():
    table = make_fake(RoiIplDepthTemplate, [], roimask_table=None, ipl_border_table=None)
    assert RoiIplDepthTemplate.__dict__['key_source'].fget(table) is None


def test_borders_key_source():
    rel = FakeRel(dict(a=1))
    assert IplBordersTemplate.__dict__['key_source'].fget(make_fake(IplBordersTemplate, [], field_or_pres_table=rel)) is rel
    assert IplBordersTemplate.__dict__['key_source'].fget(make_fake(IplBordersTemplate, [], field_or_pres_table=None)) is None


class _SubRel(FakeRel):
    def __sub__(self, other):
        other_rows = other.to_dicts()
        return FakeRel(rows=[r for r in self.rows if r not in other_rows])


class _FakeBorders(InsertRecorder):
    """IplBorders stand-in holding its own rows."""
    add_or_update = IplBordersTemplate.add_or_update
    list_missing_keys = IplBordersTemplate.list_missing_keys
    fetch1_and_norm_ch_avgs = IplBordersTemplate.fetch1_and_norm_ch_avgs
    gui = IplBordersTemplate.gui

    def __init__(self, rows=(), key_source=None, **attrs):
        super().__init__()
        self.rows = [dict(r) for r in rows]
        self.updated = []
        self.key_source = key_source
        for k, v in attrs.items():
            setattr(self, k, v)

    def __and__(self, key):
        return FakeRel(rows=[r for r in self.rows if all(r.get(k) == v for k, v in key.items())])

    def proj(self):
        return FakeRel(rows=[{k: r[k] for k in KEY} for r in self.rows])

    def update1(self, row):
        self.updated.append(dict(row))


def test_list_missing_keys():
    key2 = dict(KEY, field='d2')
    borders = _FakeBorders(rows=[dict(KEY, left=1, right=2, thick=3)], key_source=_SubRel(rows=[KEY, key2]))
    assert borders.list_missing_keys() == [key2]


def test_add_or_update_inserts_new_and_updates_existing():
    borders = _FakeBorders(rows=[dict(KEY, left=1, right=2, thick=3)])
    borders.add_or_update(key=dict(KEY), left=4, right=5, thick=6)
    assert borders.inserted == [] and borders.updated == [dict(KEY, left=4, right=5, thick=6)]

    key2 = dict(KEY, field='d2')
    borders.add_or_update(key=key2, left=7, right=8, thick=9)
    assert borders.inserted == [dict(key2, left=7, right=8, thick=9)]


# fetch1_and_norm_ch_avgs

class _UserInfo:
    def __init__(self, names):
        self.names = names

    def __call__(self):
        return self

    def get_stack_names(self, key):
        return self.names


def _field_table(avgs):
    return FakeRel(StackAverages=KeyedRel('ch_name', {
        name: FakeRel(dict(ch_average=avg)) for name, avg in avgs.items()}))


def test_fetch1_and_norm_ch_avgs_two_channels():
    ch0 = np.arange(12.).reshape(4, 3)
    ch1 = 10 - np.arange(12.).reshape(4, 3)
    borders = _FakeBorders(userinfo_table=_UserInfo(('wDataCh0', 'wDataCh1')),
                           field_or_pres_table=_field_table(dict(wDataCh0=ch0, wDataCh1=ch1)))
    a0, a1 = borders.fetch1_and_norm_ch_avgs(dict(KEY))
    assert np.allclose(a0, ch0 / 11)
    assert np.allclose(a1, 1 - ch0 / 11)


def test_fetch1_and_norm_ch_avgs_single_channel_gives_zeros():
    ch0 = np.arange(12.).reshape(4, 3)
    borders = _FakeBorders(userinfo_table=_UserInfo(('wDataCh0', None)),
                           field_or_pres_table=_field_table(dict(wDataCh0=ch0)))
    a0, a1 = borders.fetch1_and_norm_ch_avgs(dict(KEY))
    assert a0.shape == a1.shape == (4, 3)
    assert np.all(a1 == 0)


# plotting geometry

def _line_y_at(line, x):
    xs, ys = line.get_data()
    return np.interp(x, xs, ys)


def _check_border_lines(nx):
    import matplotlib.pyplot as plt
    ch = np.zeros((nx, 50))
    fig, axs = plot_field_and_fit(left=10, right=20, thick=15, ch0_avg=ch, ch1_avg=ch)
    try:
        for ax in axs:
            gcl, inl = ax.lines[:2]
            assert _line_y_at(gcl, 0) == pytest.approx(10)
            assert _line_y_at(gcl, nx - 1) == pytest.approx(20)
            assert _line_y_at(inl, nx - 1) == pytest.approx(35)
    finally:
        plt.close(fig)


def test_plot_field_and_fit_border_lines_64_wide():
    _check_border_lines(64)


@pytest.mark.xfail(strict=True, reason="BUG: plot_field_and_fit puts the right border at hard-coded x=63")
@pytest.mark.parametrize('nx', [32, 100])
def test_plot_field_and_fit_border_lines_reach_right_value_at_last_column(nx):
    _check_border_lines(nx)


@pytest.mark.xfail(strict=True, reason="BUG: plot_field uses plt.cm.get_cmap, removed in matplotlib 3.9")
def test_plot_field_smoke():
    import matplotlib.pyplot as plt
    mask = _mask(16, 32, [(3, 10), (8, 20)])
    ch = np.random.default_rng(0).random((16, 32))
    borders = _FakeBorders(rows=[dict(KEY, left=10, right=10, thick=10)],
                           userinfo_table=_UserInfo(('wDataCh0', None)),
                           field_or_pres_table=_field_table(dict(wDataCh0=ch)))

    class _Depth(InsertRecorder):
        plot_field = RoiIplDepthTemplate.plot_field

        def __and__(self, key):
            return FakeRel(rows=[dict(roi_id=1, ipl_depth=0.0), dict(roi_id=2, ipl_depth=1.0)])

    table = _Depth()
    table.ipl_border_table = _BordersCls(borders)
    table.roimask_table = FakeRel(dict(roi_mask=mask))
    table.plot_field(key=dict(KEY))
    assert len(plt.gcf().axes) >= 2
    plt.close('all')


class _BordersCls:
    """Callable like a table class: ``cls()`` and ``cls & key`` both work."""

    def __init__(self, inst):
        self.inst = inst

    def __call__(self):
        return self.inst

    def __and__(self, key):
        return self.inst & key


# gui

@pytest.fixture
def captured_interact(monkeypatch):
    """Replace ipywidgets.interact by a version that builds the real `interactive` widget and keeps it."""
    import ipywidgets
    captured = {}

    def interact(**kwargs):
        def decorator(f):
            captured['widget'] = ipywidgets.interactive(f, **kwargs)
            captured['f'] = f
            return f
        return decorator

    monkeypatch.setattr(ipywidgets, 'interact', interact)
    monkeypatch.setattr(ipl, 'plot_field_and_fit', lambda *a, **k: None)
    return captured


def _gui_borders(nx, ny, rows=()):
    ch = np.random.default_rng(0).random((nx, ny))
    return _FakeBorders(rows=rows, userinfo_table=_UserInfo(('wDataCh0', None)),
                        field_or_pres_table=_field_table(dict(wDataCh0=ch)))


def _slider(widget, name):
    return {w.description: w for w in widget.kwargs_widgets}[name]


def test_gui_save_calls_add_or_update(captured_interact):
    borders = _gui_borders(64, 64)
    borders.gui(dict(KEY), left0=12, right0=14, thick0=30)
    captured_interact['f'](left=12, right=14, thick=30, save=True)
    assert borders.inserted == [dict(KEY, left=12, right=14, thick=30)]


@pytest.mark.xfail(strict=True, reason="BUG: gui passes sliders as bot/top, which do not match plot_fit's left/right")
def test_gui_uses_custom_border_sliders(captured_interact):
    borders = _gui_borders(64, 64)
    borders.gui(dict(KEY), left0=12, right0=14, thick0=30)
    widget = captured_interact['widget']
    left, right = _slider(widget, 'left'), _slider(widget, 'right')
    assert (left.min, left.max, left.value) == (1, 63, 12)
    assert (right.min, right.max, right.value) == (1, 63, 14)


def test_gui_starts_from_stored_borders(captured_interact):
    borders = _gui_borders(64, 64, rows=[dict(KEY, left=5, right=7, thick=20)])
    borders.gui(dict(KEY))
    widget = captured_interact['widget']
    assert _slider(widget, 'thick').value == 20


@pytest.mark.xfail(strict=True, reason="BUG: gui border sliders are bounded by the field width, not its depth")
def test_gui_border_sliders_span_depth_axis(captured_interact):
    borders = _gui_borders(64, 32)
    borders.gui(dict(KEY), left0=12, right0=14, thick0=10)
    widget = captured_interact['widget']
    assert _slider(widget, 'left').max == 31
    assert _slider(widget, 'right').max == 31
    assert _slider(widget, 'thick').max == 31
