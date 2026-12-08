"""Field location tables (djimaging.tables.location.location) without a database: key sources, optional
presentation table, NaN handling in make and the plotting helpers.

The geometry of make (optic disk subtraction, presentation heuristic, eye/orientation mirroring) is tested in
test_location_helpers.py; this file adds what is not covered there.
"""
import warnings

import matplotlib
import numpy as np
import pytest
from matplotlib import pyplot as plt

from djimaging.tables.location import location
from djimaging.tables.location.location import (
    RelativeFieldLocationTemplate, RetinalFieldLocationTemplate, plot_relxy_pos, plot_relyz_pos)
from tests.tables._fake_dj import FakeRel, make_fake

matplotlib.use('Agg')


@pytest.fixture(autouse=True)
def _no_show(monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda *a, **k: None)
    yield
    plt.close('all')


class _JoinRel(FakeRel):
    """Relation whose join (``*``) returns the tuple of both operands, to check what key_source joins."""

    def __init__(self, name):
        super().__init__()
        self.name = name

    def __mul__(self, other):
        return ('join', self.name, other.name)


# ---------------------------------------------------------------- key_source

def test_relative_field_location_key_source_joins_optic_disk_and_field():
    table = make_fake(RelativeFieldLocationTemplate, ['key_source'],
                      opticdisk_table=_JoinRel('od'), field_table=_JoinRel('field'))
    assert table.key_source == ('join', 'od', 'field')


def test_retinal_field_location_key_source_joins_relative_location_and_orientation():
    table = make_fake(RetinalFieldLocationTemplate, ['key_source'],
                      relativefieldlocation_table=_JoinRel('rel'), retina_orientation_table=_JoinRel('orient'))
    assert table.key_source == ('join', 'rel', 'orient')


@pytest.mark.parametrize('template,attrs', [
    (RelativeFieldLocationTemplate, ('opticdisk_table', 'field_table')),
    (RetinalFieldLocationTemplate, ('relativefieldlocation_table', 'retina_orientation_table')),
])
def test_key_source_none_while_upstream_tables_unbound(template, attrs):
    # Unbound abstract properties return None: key_source must not raise (the template is importable unbound)
    table = make_fake(template, ['key_source', *attrs])
    assert table.key_source is None


# ---------------------------------------------------------------- RelativeFieldLocation.make

def test_presentation_table_is_optional_by_default():
    table = make_fake(RelativeFieldLocationTemplate, ['make', 'presentation_table'],
                      opticdisk_table=FakeRel(dict(odx=10., ody=20., odz=30.)),
                      field_table=FakeRel(dict(absx=15., absy=10., absz=31.)))
    assert table.presentation_table is None
    table.make(dict(field='f1'))
    e = table.inserted[0]
    assert (e['relx'], e['rely'], e['relz']) == pytest.approx((5., -10., 1.))


def test_relative_field_location_integer_positions():
    # Positions may come as integers (e.g. from a header); the subtraction must not wrap or truncate
    table = make_fake(RelativeFieldLocationTemplate, ['make'], presentation_table=None,
                      opticdisk_table=FakeRel(dict(odx=np.int32(1000), ody=np.int32(-5), odz=np.int32(0))),
                      field_table=FakeRel(dict(absx=np.int32(-1000), absy=np.int32(5), absz=np.int32(3))))
    table.make(dict(field='f1'))
    e = table.inserted[0]
    assert (e['relx'], e['rely'], e['relz']) == (-2000, 10, 3)


def test_relative_field_location_presentations_far_only_in_z_keep_field_position():
    # The heuristic compares x and y only; a z difference alone does not replace the field position
    table = make_fake(RelativeFieldLocationTemplate, ['make'],
                      opticdisk_table=FakeRel(dict(odx=0., ody=0., odz=0.)),
                      field_table=FakeRel(dict(absx=100., absy=200., absz=10.)),
                      presentation_table=FakeRel(rows=[dict(absx=100., absy=200., absz=900.)]))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        table.make(dict(field='f1'))
    e = table.inserted[0]
    assert (e['relx'], e['rely'], e['relz']) == pytest.approx((100., 200., 10.))


def test_relative_field_location_boundary_200um_keeps_field_position():
    # The threshold is strict (> 200 um): exactly 200 um is still consistent
    table = make_fake(RelativeFieldLocationTemplate, ['make'],
                      opticdisk_table=FakeRel(dict(odx=0., ody=0., odz=0.)),
                      field_table=FakeRel(dict(absx=0., absy=0., absz=0.)),
                      presentation_table=FakeRel(rows=[dict(absx=200., absy=-200., absz=5.)]))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        table.make(dict(field='f1'))
    e = table.inserted[0]
    assert (e['relx'], e['rely'], e['relz']) == pytest.approx((0., 0., 0.))


def test_relative_field_location_presentation_outlier_in_y_only_is_excluded():
    pres = [dict(absx=500., absy=600., absz=1.), dict(absx=502., absy=50_000., absz=99.)]
    table = make_fake(RelativeFieldLocationTemplate, ['make'],
                      opticdisk_table=FakeRel(dict(odx=0., ody=0., odz=0.)),
                      field_table=FakeRel(dict(absx=0., absy=0., absz=0.)),
                      presentation_table=FakeRel(rows=pres))
    with pytest.warns(UserWarning, match='different from the presentation'):
        table.make(dict(field='f1'))
    e = table.inserted[0]
    assert (e['relx'], e['rely'], e['relz']) == pytest.approx((500., 600., 1.))


# ---------------------------------------------------------------- RetinalFieldLocation.make, NaN

class _Orientation(FakeRel):
    def __init__(self, eye, orientation_deg):
        super().__init__()
        self.eye, self.orientation_deg = eye, orientation_deg

    def get_eye_and_orientation(self, key):
        return self.eye, self.orientation_deg


def test_retinal_field_location_nan_relative_position_inserts_null():
    table = make_fake(RetinalFieldLocationTemplate, ['make'],
                      retina_orientation_table=_Orientation('right', 45.),
                      relativefieldlocation_table=FakeRel(dict(relx=np.float32(np.nan), rely=np.float32(10.))))
    table.make(dict(field='f1'))
    e = table.inserted[0]
    assert e['ventral_dorsal_pos_um'] is None
    assert e['temporal_nasal_pos_um'] is None
    assert e['field'] == 'f1'


def test_retinal_field_location_float32_inputs_give_python_floats():
    table = make_fake(RetinalFieldLocationTemplate, ['make'],
                      retina_orientation_table=_Orientation('left', 180.),
                      relativefieldlocation_table=FakeRel(dict(relx=np.float32(30.), rely=np.float32(-40.))))
    table.make(dict(field='f1'))
    e = table.inserted[0]
    # 180 deg flips both axes: rotated (-30, 40); ventral_dorsal = 30, left eye temporal_nasal = -40
    assert type(e['ventral_dorsal_pos_um']) is float and type(e['temporal_nasal_pos_um']) is float
    assert (e['ventral_dorsal_pos_um'], e['temporal_nasal_pos_um']) == pytest.approx((30., -40.), abs=1e-4)


# ---------------------------------------------------------------- plots

def _axes():
    return plt.gcf().axes[0]


def test_plot_relxy_pos_igor_local_inverts_both_axes():
    plot_relxy_pos(np.array([1., 2.]), np.array([3., 4.]), view='igor_local')
    ax = _axes()
    assert ax.xaxis_inverted() and ax.yaxis_inverted()
    # x axis shows rely, y axis shows relx
    np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[3., 1.], [4., 2.]])
    assert (ax.get_xlabel(), ax.get_ylabel()) == ('rely', 'relx')


def test_plot_relxy_pos_igor_setup_inverts_y_only():
    plot_relxy_pos(np.array([1.]), np.array([3.]), view='igor_setup')
    ax = _axes()
    assert not ax.xaxis_inverted() and ax.yaxis_inverted()


def test_plot_relyz_pos_views():
    plot_relyz_pos(np.array([1., 2.]), np.array([5., 6.]), view='igor_local')
    ax = _axes()
    assert ax.xaxis_inverted() and not ax.yaxis_inverted()
    np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[1., 5.], [2., 6.]])
    plt.close('all')
    plot_relyz_pos(np.array([1.]), np.array([5.]), view='igor_setup')
    ax = _axes()
    assert not ax.xaxis_inverted() and not ax.yaxis_inverted()


@pytest.mark.parametrize('func', [plot_relxy_pos, plot_relyz_pos])
def test_plot_unknown_view_raises(func):
    with pytest.raises(NotImplementedError):
        func(np.array([1.]), np.array([2.]), view='bogus')


def test_relative_field_location_plot_passes_positions(monkeypatch):
    calls = []
    monkeypatch.setattr(location, 'plot_relxy_pos', lambda *a, **k: calls.append((a, k)))
    table = make_fake(RelativeFieldLocationTemplate, ['plot'])
    table.to_arrays = FakeRel(rows=[dict(relx=1., rely=2.), dict(relx=3., rely=4.)]).to_arrays
    table.plot(view='igor_setup')
    (relx, rely), kwargs = calls[0]
    np.testing.assert_array_equal(relx, [1., 3.])
    np.testing.assert_array_equal(rely, [2., 4.])
    assert kwargs == dict(view='igor_setup')


class _RetinalRel(FakeRel):
    """Rows of RetinalFieldLocation; restriction by a dict selects the matching row."""

    def __and__(self, other):
        if isinstance(other, dict):
            return FakeRel(rows=[r for r in self.rows if r['field'] == other['field']])
        return self


def _retinal_plot_table():
    rows = [dict(field='f1', temporal_nasal_pos_um=10., ventral_dorsal_pos_um=-5.),
            dict(field='f2', temporal_nasal_pos_um=-20., ventral_dorsal_pos_um=30.)]
    rel = _RetinalRel(rows=rows)

    table = make_fake(RetinalFieldLocationTemplate, ['plot'])
    table.to_arrays = rel.to_arrays
    type(table).__and__ = lambda self, other: rel & other
    return table


def test_retinal_field_location_plot_all_and_key():
    table = _retinal_plot_table()
    table.plot()
    ax = _axes()
    # x: temporal_nasal, y: ventral_dorsal
    np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[10., -5.], [-20., 30.]])
    assert len(ax.collections) == 1 and ax.get_legend() is None
    plt.close('all')

    table.plot(key=dict(field='f2'))
    ax = _axes()
    assert len(ax.collections) == 2
    np.testing.assert_array_equal(ax.collections[1].get_offsets(), [[-20., 30.]])
    assert ax.get_legend() is not None
    assert (ax.get_xlabel(), ax.get_ylabel()) == ('temporal_nasal_pos_um', 'ventral_dorsal_pos_um')
