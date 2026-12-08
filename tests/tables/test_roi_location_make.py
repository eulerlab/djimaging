"""ROI location tables (djimaging.tables.location.roi_location) on synthetic ROI masks (fake relations, no database).

Conventions under test (module docstring and definitions): ROI masks hold ``-roi_id`` for ROI pixels and are in the
stored ("normal view") orientation, axis 0 = first mask axis (d1), axis 1 = second mask axis (d2). For xy fields the
position wrt the field centre is ``relx = -d2``, ``rely = -d1`` (XCoord towards the curtain, YCoord to the right);
for xz fields ``rely = -d1``, ``relz = +d2`` with the z step as pixel size of axis 1.
RelativeRoiLocation adds the field position relative to the optic disk, RetinalRoiLocation rotates into retinal
coordinates. The retinal geometry itself is tested in test_location_helpers.py.
"""
import matplotlib
import numpy as np
import pytest
from matplotlib import pyplot as plt

from djimaging.tables.location import roi_location
from djimaging.tables.location.roi_location import (
    RelativeRoiLocationTemplate, RelativeRoiLocationWrtFieldTemplate, RetinalRoiLocationTemplate)
from djimaging.utils.scanm.setup_utils import get_retinal_position
from tests.tables._fake_dj import FakeRel, FilterRel, make_fake

matplotlib.use('Agg')

KEY = dict(experimenter='x', date='2024-01-01', exp_num=1, raw_id=1, field='f1', roi_id=1)


def _mask(shape, rois):
    """Background 1 (as in RoiMask), ROI pixels -roi_id; `rois` maps roi_id -> list of (row, col)."""
    mask = np.ones(shape, dtype=int)
    for roi_id, pixels in rois.items():
        for r, c in pixels:
            mask[r, c] = -roi_id
    return mask


def _wrt_field_table(mask, roi_id=1, pixel_size_um=2., z_step_um=5., scan_type='xy', angles=(0.,)):
    presentation = FakeRel(ScanInfo=FakeRel(rows=[dict(angle_deg=a) for a in angles]))
    return make_fake(RelativeRoiLocationWrtFieldTemplate, ['make'],
                     roi_table=FakeRel(dict(roi_id=roi_id)),
                     roi_mask_table=FakeRel(dict(roi_mask=mask)),
                     field_table=FakeRel(dict(pixel_size_um=pixel_size_um, z_step_um=z_step_um, scan_type=scan_type)),
                     presentation_table=presentation)


def _wrt_field(mask, roi_id=1, **kwargs):
    table = _wrt_field_table(mask, roi_id=roi_id, **kwargs)
    table.make(dict(KEY, roi_id=roi_id))
    assert len(table.inserted) == 1
    e = table.inserted[0]
    return e['relx_wrt_field'], e['rely_wrt_field'], e['relz_wrt_field']


# ---------------------------------------------------------------- RelativeRoiLocationWrtField.make, xy

def test_wrt_field_xy_axes_signs_and_units():
    # 5 x 7 mask, centre at (row 2, col 3); ROI at (row 0, col 6): d1 = -2 px, d2 = +3 px, 2 um per pixel
    mask = _mask((5, 7), {1: [(0, 6)]})
    relx, rely, relz = _wrt_field(mask, pixel_size_um=2.)
    assert (relx, rely, relz) == pytest.approx((-6., 4., 0.))


def test_wrt_field_xy_insert_keeps_key():
    table = _wrt_field_table(_mask((4, 4), {1: [(0, 0)]}))
    table.make(dict(KEY))
    entry = table.inserted[0]
    assert {k: entry[k] for k in KEY} == KEY
    assert set(entry) == set(KEY) | {'relx_wrt_field', 'rely_wrt_field', 'relz_wrt_field'}


@pytest.mark.parametrize('shape', [(4, 6), (5, 7), (64, 64)])
def test_wrt_field_xy_centred_roi_is_zero(shape):
    n1, n2 = shape
    pixels = [(r, c) for r in ((n1 - 1) // 2, n1 // 2) for c in ((n2 - 1) // 2, n2 // 2)]
    relx, rely, relz = _wrt_field(_mask(shape, {1: pixels}))
    assert (relx, rely, relz) == pytest.approx((0., 0., 0.), abs=1e-12)


def test_wrt_field_xy_mirrored_rois_have_mirrored_positions():
    mask = _mask((6, 8), {1: [(0, 1), (1, 1)], 2: [(4, 6), (5, 6)]})
    p1 = np.array(_wrt_field(mask, roi_id=1))
    p2 = np.array(_wrt_field(mask, roi_id=2))
    assert p1[:2] + p2[:2] == pytest.approx([0., 0.], abs=1e-12)
    assert np.all(p1[:2] != 0)


def test_wrt_field_xy_uses_roi_id_of_roi_table():
    # Each ROI is found by its own label; the centre of mass of a multi-pixel ROI is used
    mask = _mask((5, 5), {1: [(0, 0)], 7: [(4, 3), (4, 4)]})
    assert _wrt_field(mask, roi_id=1, pixel_size_um=1.) == pytest.approx((2., 2., 0.))
    assert _wrt_field(mask, roi_id=7, pixel_size_um=1.) == pytest.approx((-1.5, -2., 0.))


def test_wrt_field_xy_scales_with_pixel_size_and_ignores_z_step():
    mask = _mask((5, 7), {1: [(1, 5)]})
    p1 = np.array(_wrt_field(mask, pixel_size_um=1., z_step_um=1.))
    p3 = np.array(_wrt_field(mask, pixel_size_um=3., z_step_um=10.))
    assert p3 == pytest.approx(3 * p1)


def test_wrt_field_xy_consistent_moves():
    """Moving the ROI along the second mask axis changes only relx, along the first only rely (both decreasing)."""
    base = np.array(_wrt_field(_mask((9, 9), {1: [(4, 4)]}), pixel_size_um=1.))
    right = np.array(_wrt_field(_mask((9, 9), {1: [(4, 6)]}), pixel_size_um=1.))
    down = np.array(_wrt_field(_mask((9, 9), {1: [(6, 4)]}), pixel_size_um=1.))
    assert right - base == pytest.approx([-2., 0., 0.])
    assert down - base == pytest.approx([0., -2., 0.])


def test_wrt_field_xy_rotation_preserves_distance_and_turns_by_angle():
    mask = _mask((9, 9), {1: [(1, 6)]})
    p0 = np.array(_wrt_field(mask, angles=(0.,))[:2])
    for ang in (30., 90., 180., -45.):
        p = np.array(_wrt_field(mask, angles=(ang, ang))[:2])
        assert np.hypot(*p) == pytest.approx(np.hypot(*p0))
        cos = p @ p0 / (np.hypot(*p) * np.hypot(*p0))
        assert cos == pytest.approx(np.cos(np.deg2rad(ang)))
    assert np.array(_wrt_field(mask, angles=(360.,))[:2]) == pytest.approx(p0)


def test_wrt_field_different_angles_raise():
    table = _wrt_field_table(_mask((4, 4), {1: [(0, 0)]}), angles=(0., 90.))
    with pytest.raises(AssertionError, match='different angles'):
        table.make(dict(KEY))
    assert table.inserted == []


def test_wrt_field_missing_roi_raises():
    table = _wrt_field_table(_mask((4, 4), {2: [(0, 0)]}), roi_id=1)
    with pytest.raises(ValueError, match='not found'):
        table.make(dict(KEY))


def test_wrt_field_unknown_scan_type_raises():
    table = _wrt_field_table(_mask((4, 4), {1: [(0, 0)]}), scan_type='xyz')
    with pytest.raises(NotImplementedError):
        table.make(dict(KEY))
    assert table.inserted == []


# ---------------------------------------------------------------- RelativeRoiLocationWrtField.make, xz

def test_wrt_field_xz_axes_signs_and_units():
    # 5 x 7 mask (x lines, z): ROI at (row 0, col 6): d1 = -2 px * 2 um, d2 = +3 px * 5 um (z step)
    mask = _mask((5, 7), {1: [(0, 6)]})
    relx, rely, relz = _wrt_field(mask, scan_type='xz', pixel_size_um=2., z_step_um=5.)
    assert (relx, rely, relz) == pytest.approx((0., 4., 15.))


def test_wrt_field_xz_and_xy_agree_on_first_axis():
    """The first mask axis is the same scan axis in xy and xz fields, so it maps to the same YCoord."""
    mask = _mask((5, 7), {1: [(0, 6)]})
    assert _wrt_field(mask, scan_type='xz')[1] == pytest.approx(_wrt_field(mask, scan_type='xy')[1])


# ---------------------------------------------------------------- key_source

def _key_source(template, **attrs):
    return vars(template)['key_source'].fget(make_fake(template, [], **attrs))


def test_wrt_field_key_source():
    roi = FilterRel(rows=[dict(field='f1', roi_id=1, extra=3)], primary_key=['field', 'roi_id'])
    assert _key_source(RelativeRoiLocationWrtFieldTemplate, roi_table=roi).to_dicts() == [dict(field='f1', roi_id=1)]
    # Unbound (abstract) tables: no key source instead of a crash
    assert _key_source(RelativeRoiLocationWrtFieldTemplate) is None


def test_relative_key_source_requires_field_location():
    class _Rel(FakeRel):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def proj(self):
            return self

        def __and__(self, other):
            return ('and', self.name, other.name)

        def __mul__(self, other):
            return ('mul', self.name, other.name)

    assert _key_source(RelativeRoiLocationTemplate, relative_field_location_wrt_field_table=_Rel('wrt'),
                       relative_field_location_table=_Rel('field')) == ('and', 'wrt', 'field')
    assert _key_source(RelativeRoiLocationTemplate) is None
    assert _key_source(RetinalRoiLocationTemplate, relative_roi_location_table=_Rel('roi'),
                       retina_orientation_table=_Rel('orient')) == ('mul', 'roi', 'orient')
    assert _key_source(RetinalRoiLocationTemplate) is None


# ---------------------------------------------------------------- chain to retinal coordinates

class _Orientation(FakeRel):
    def __init__(self, eye, orientation_deg):
        super().__init__()
        self.eye, self.orientation_deg = eye, orientation_deg

    def get_eye_and_orientation(self, key):
        return self.eye, self.orientation_deg


@pytest.mark.parametrize('eye,orientation', [('right', 0.), ('left', 0.), ('right', 90.), ('left', 225.)])
def test_chain_wrt_field_to_retinal(eye, orientation):
    """ROI position wrt field -> + field position wrt optic disk -> retinal coordinates, as for a field centre."""
    mask = _mask((5, 7), {1: [(0, 6)]})  # relx_wrt_field = -6, rely_wrt_field = 4 (2 um pixels)
    wrt = _wrt_field_table(mask)
    wrt.make(dict(KEY))
    wrt_row = wrt.inserted[0]

    rel = make_fake(RelativeRoiLocationTemplate, ['make'],
                    field_table=FakeRel(dict(pixel_size_um=2., scan_type='xy')),
                    relative_field_location_wrt_field_table=FakeRel(wrt_row),
                    relative_field_location_table=FakeRel(dict(relx=-300., rely=120., relz=-20.)))
    rel.make(dict(KEY))
    rel_row = rel.inserted[0]
    assert (rel_row['relx'], rel_row['rely'], rel_row['relz']) == pytest.approx((-306., 124., -20.))

    ret = make_fake(RetinalRoiLocationTemplate, ['make'], relative_roi_location_table=FakeRel(rel_row),
                    retina_orientation_table=_Orientation(eye, orientation))
    ret.make(dict(KEY))
    entry = ret.inserted[0]
    vd, tn = get_retinal_position(rel_xcoord_um=-306., rel_ycoord_um=124., rotation=orientation, eye=eye)
    assert (entry['ventral_dorsal_pos_um'], entry['temporal_nasal_pos_um']) == pytest.approx((vd, tn))
    assert np.hypot(entry['ventral_dorsal_pos_um'], entry['temporal_nasal_pos_um']) == pytest.approx(
        np.hypot(-306., 124.))


def test_relative_roi_location_ignores_relz_wrt_field_for_xy():
    rel = make_fake(RelativeRoiLocationTemplate, ['make'],
                    field_table=FakeRel(dict(pixel_size_um=2., scan_type='xy')),
                    relative_field_location_wrt_field_table=FakeRel(
                        dict(relx_wrt_field=0., rely_wrt_field=0., relz_wrt_field=0.)),
                    relative_field_location_table=FakeRel(dict(relx=1., rely=2., relz=3.)))
    rel.make(dict(KEY))
    assert {k: rel.inserted[0][k] for k in KEY} == KEY


# ---------------------------------------------------------------- plots

@pytest.fixture
def no_show(monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda *a, **k: None)
    yield
    plt.close('all')


def _self_rel(template, rows, **attrs):
    """Fake table that has `template.plot` and is itself a relation with `rows` (for `self & restriction`)."""
    fake_cls = type(f'Fake{template.__name__}Rel', (FakeRel,), {'plot': vars(template)['plot']})
    return fake_cls(rows=rows, **attrs)


def _plot_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(roi_location, 'plot_relxy_pos', lambda *a, **k: calls.append(('xy', a, k)))
    monkeypatch.setattr(roi_location, 'plot_relyz_pos', lambda *a, **k: calls.append(('yz', a, k)))
    return calls


@pytest.mark.parametrize('template,cols', [
    (RelativeRoiLocationWrtFieldTemplate, ('relx_wrt_field', 'rely_wrt_field', 'relz_wrt_field')),
    (RelativeRoiLocationTemplate, ('relx', 'rely', 'relz')),
])
@pytest.mark.parametrize('scan_type,kind,idx', [('xy', 'xy', (0, 1)), ('xz', 'yz', (1, 2))])
def test_location_plot_dispatch(monkeypatch, template, cols, scan_type, kind, idx):
    calls = _plot_calls(monkeypatch)
    rows = [dict(zip(cols, (1., 2., 3.))), dict(zip(cols, (4., 5., 6.)))]
    table = _self_rel(template, rows, field_table=FakeRel(rows=[dict(scan_type=scan_type)] * 2))
    table.plot(view='igor_local')
    assert len(calls) == 1
    got_kind, args, kwargs = calls[0]
    assert got_kind == kind
    assert np.asarray(args[0]) == pytest.approx([rows[0][cols[idx[0]]], rows[1][cols[idx[0]]]])
    assert np.asarray(args[1]) == pytest.approx([rows[0][cols[idx[1]]], rows[1][cols[idx[1]]]])
    assert kwargs == dict(view='igor_local')


@pytest.mark.parametrize('template', [RelativeRoiLocationWrtFieldTemplate, RelativeRoiLocationTemplate])
@pytest.mark.parametrize('scan_types,error', [(('xy', 'xz'), ValueError), (('xyz',), NotImplementedError)])
def test_location_plot_errors(monkeypatch, template, scan_types, error):
    _plot_calls(monkeypatch)
    row = dict(relx=0., rely=0., relz=0., relx_wrt_field=0., rely_wrt_field=0., relz_wrt_field=0.)
    table = _self_rel(template, [row], field_table=FakeRel(rows=[dict(scan_type=s) for s in scan_types]))
    with pytest.raises(error):
        table.plot()


@pytest.mark.parametrize('with_key', [False, True])
def test_retinal_roi_location_plot(no_show, with_key):
    table = _self_rel(RetinalRoiLocationTemplate, [dict(temporal_nasal_pos_um=10., ventral_dorsal_pos_um=-20.)])
    table.plot(key=dict(KEY) if with_key else None)
    ax = plt.gcf().axes[0]
    assert ax.get_xlabel() == 'temporal_nasal_pos_um'
    assert ax.get_ylabel() == 'ventral_dorsal_pos_um'
    assert len(ax.collections) == (2 if with_key else 1)
    assert np.asarray(ax.collections[0].get_offsets())[0].tolist() == pytest.approx([10., -20.])
