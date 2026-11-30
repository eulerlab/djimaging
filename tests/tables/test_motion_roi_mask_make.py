"""MotionRoiMask on synthetic recordings with known global and per-ROI motion (fake relations, no database, patched
recording loader): both field-mask sources, pooling groups, sign conventions of the stored shifts, integer and subpixel
per-ROI shifts, ROIs moved off the field, ROI ids preserved."""
import numpy as np
import pytest
from scipy import ndimage

from djimaging.tables.motion_correction import motion_roi_mask as mrm
from djimaging.tables.motion_correction.motion_detection import DEFAULT_MOTION_PARAMS
from djimaging.tables.motion_correction.motion_roi_mask import MotionRoiMaskTemplate as T
from djimaging.utils.mask_utils import shift_array
from djimaging.utils.motion import roi_ids_from_mask
from djimaging.utils.motion.registration import MotionEstimate
from djimaging.utils.motion.roi_shifts import roi_centroids
from tests.tables._fake_dj import FakeRel, FilterRel
from tests.tables.test_motion_detection_make import _field_images, _shift

PRES_PK = ['field', 'stim_name', 'cond1']
REF = dict(field='f1', stim_name='noise', cond1='control')
P2 = dict(field='f1', stim_name='chirp', cond1='control')
P3 = dict(field='f1', stim_name='sine', cond1='control')
P4 = dict(field='f1', stim_name='chirp', cond1='drug')
N_FRAMES = 8


def _mask_img():
    img, _, mask = _field_images()
    mask = np.where(mask < 0, 3 * mask - 1, mask)  # non-contiguous ids: -4, -7, ...
    return img, mask


class _Det(FilterRel):
    def get_motion(self, key):
        slow = np.tile(np.asarray((self & key).fetch1('slow'), float), (2, 1))
        return MotionEstimate(bin_frames=4, bin_centers=np.array([1.5, 5.5]), disp_bins=slow, slow_bins=slow,
                              n_frames=N_FRAMES)


class _Table(FilterRel):
    make = T.make
    get_field_mask = T.get_field_mask
    _pooling_group = T._pooling_group
    _reference_table = T.__dict__['_reference_table']
    key_source = T.__dict__['key_source']  # getattr(T, 'key_source') is evaluated by DataJoint's metaclass
    get_weights = T.get_weights


def _setup(monkeypatch, glob=(0, 0), roi_shift=(0., 0.), meas=None, pooling='cond1', refined=None,
           detected=(REF, P2, P3, P4)):
    """Presentations whose content is displaced by ``glob`` (slow motion, corrected) + ``roi_shift`` (per ROI);
    MotionDetection measured the per-ROI shifts ``meas`` (default ``roi_shift``) in every non-reference presentation."""
    img, mask = _mask_img()
    n = len(roi_ids_from_mask(mask))
    meas = roi_shift if meas is None else meas
    raw = np.repeat(_shift(img, np.add(glob, roi_shift))[:, :, None], N_FRAMES, axis=2).astype(np.float32)
    det_rows = []
    for p in detected:
        is_ref = p == REF
        det_rows.append(dict(p, motion_params_id=1, npixartifact_qc=0, slow=(0., 0.) if is_ref else glob,
                             roi_shifts_meas=np.tile(np.zeros(2) if is_ref else meas, (n, 1)),
                             roi_shift_quality=np.ones(n)))
    params = {**DEFAULT_MOTION_PARAMS, 'pooling': pooling}
    ref_tab = FakeRel(motion_params_table=FakeRel(get_params=lambda key: params),
                      get_reference=lambda key: dict(ch0=img))
    det = _Det(rows=det_rows, primary_key=PRES_PK + ['motion_params_id'], motion_reference_table=ref_tab,
               roi_mask_table=FilterRel(dict(REF, roi_mask=mask), primary_key=['field']),
               presentation_table=FilterRel(rows=[REF, P2, P3, P4], primary_key=PRES_PK),
               userinfo_table=None, raw_params_table=None)

    def load(pres_tab, userinfo, raw_params, key, structural):
        assert structural is False
        return dict(ch0=img[:, :, None].repeat(N_FRAMES, 2).astype(np.float32) if key['stim_name'] == 'noise' else raw)

    monkeypatch.setattr(mrm, 'load_presentation_channels', load)
    refined_tab = None if refined is None else FakeRel(get_mask=lambda key: refined)
    table = _Table(motion_detection_table=det, refined_roi_mask_table=refined_tab, Roi=FilterRel())
    return table, mask


def _run(monkeypatch, pres=P2, **kws):
    table, mask = _setup(monkeypatch, **kws)
    key = dict(pres, motion_params_id=1)
    table.make(key)
    assert len(table.inserted) == 1
    return table, key, table.inserted[0], table.Roi.inserted, mask


def test_reference_presentation_is_field_mask(monkeypatch):
    table, key, row, parts, mask = _run(monkeypatch, pres=REF)
    assert row['is_reference'] is True and row['n_pooled'] == 0 and row['lam'] is None
    assert (row['shift_dx'], row['shift_dy']) == (0, 0) and row['pooling'] == 'cond1'
    assert np.array_equal(row['roi_mask'], mask)
    ids = np.abs(roi_ids_from_mask(mask))
    assert [p['roi_id'] for p in parts] == list(ids)
    for p in parts:
        assert (p['shift_x'], p['shift_y']) == (0., 0.) and p['n_px'] == p['n_px_ref'] > 0
        assert not (p['low_contrast'] or p['at_limit'] or p['inconsistent'] or p['low_quality'])
        assert isinstance(p['roi_id'], int)


@pytest.mark.parametrize('glob', [(3, -2), (-1, 2)])
def test_global_shift_sign_convention(monkeypatch, glob):
    """Raw content at p + glob: the stored mask is the field mask moved by glob, shift_array(roi_mask, (dx, dy)) gives
    the field mask back (as RoiMaskPresentation)."""
    table, key, row, parts, mask = _run(monkeypatch, glob=glob)
    assert row['is_reference'] is False
    assert (row['shift_dx'], row['shift_dy']) == (-glob[0], -glob[1])
    assert isinstance(row['shift_dx'], int) and isinstance(row['n_pooled'], int)
    assert np.array_equal(row['roi_mask'], shift_array(mask, glob, cval=1))
    back = shift_array(row['roi_mask'], (row['shift_dx'], row['shift_dy']), cval=1)
    inner = (slice(5, -5), slice(5, -5))
    assert np.array_equal(back[inner], mask[inner])
    # per-ROI shifts are relative to the registered stack: zero here
    assert np.allclose([[p['shift_x'], p['shift_y']] for p in parts], 0, atol=1e-6)


def test_integer_roi_shift_pooled_over_cond1(monkeypatch):
    glob, s = (2, 1), (1., 0.)
    table, key, row, parts, mask = _run(monkeypatch, glob=glob, roi_shift=s)
    assert row['n_pooled'] == 2  # P2 and P3 (control, without the reference), not P4 (drug)
    assert np.allclose([[p['shift_x'], p['shift_y']] for p in parts], s, atol=1e-6)
    expected = shift_array(shift_array(mask, (1, 0), cval=1), glob, cval=1)
    assert np.array_equal(row['roi_mask'], expected)
    # weights live in the frame of the registered stack: field mask moved by the per-ROI shift only
    ids, w, shifts = table.get_weights(key)
    assert np.array_equal(ids, np.abs(roi_ids_from_mask(mask)))
    assert np.allclose(shifts, s, atol=1e-6)
    cent_w = np.array([ndimage.center_of_mass(wi) for wi in w])
    assert np.allclose(cent_w, roi_centroids(mask) + np.array(s), atol=1e-6)


def test_subpixel_roi_shift(monkeypatch):
    table, key, row, parts, mask = _run(monkeypatch, roi_shift=(0.5, -0.5))
    ids, w, shifts = table.get_weights(key)
    assert np.allclose(shifts, (0.5, -0.5), atol=1e-6)
    frac = w[(w > 0) & (w < 1)]
    assert frac.size > 0 and np.all(frac <= 1)
    # bilinear weights keep the ROI's mass and move its centroid by the subpixel shift
    n_ref = np.array([p['n_px_ref'] for p in parts])
    assert np.allclose(w.sum(axis=(1, 2)), n_ref, atol=1e-4)
    cent_w = np.array([ndimage.center_of_mass(wi) for wi in w])
    assert np.allclose(cent_w, roi_centroids(mask) + np.array([0.5, -0.5]), atol=1e-4)
    # n_px counts the pixels with weight >= 0.5 (a half-pixel shift can make a ROI one pixel longer)
    assert [p['n_px'] for p in parts] == [int((wi >= 0.5).sum()) for wi in w]


def test_pooling_per_presentation(monkeypatch):
    table, key, row, parts, mask = _run(monkeypatch, pooling='presentation', roi_shift=(1., 0.))
    assert row['pooling'] == 'presentation' and row['n_pooled'] == 1
    assert row['lam'] == pytest.approx(DEFAULT_MOTION_PARAMS['lam_single'])
    assert np.allclose([[p['shift_x'], p['shift_y']] for p in parts], (1, 0), atol=1e-6)


def test_pooling_group(monkeypatch):
    table, _ = _setup(monkeypatch)
    cond1 = dict(pooling='cond1')
    k2, k4 = dict(P2, motion_params_id=1), dict(P4, motion_params_id=1)
    assert table._pooling_group(k2, cond1) == [P2, P3]
    assert table._pooling_group(k4, cond1) == [P4]
    assert table._pooling_group(k2, dict(pooling='presentation')) == [P2]
    # the reference presentation is never part of a group
    assert table._pooling_group(dict(REF, motion_params_id=1), dict(pooling='presentation')) == []


def test_pooling_group_without_cond1_in_presentation_key(monkeypatch):
    table, _ = _setup(monkeypatch)
    pres = table.motion_detection_table.presentation_table
    pres.primary_key = ['field', 'stim_name']
    pres.rows = [{k: r[k] for k in pres.primary_key} for r in pres.rows][:3]
    det = table.motion_detection_table
    det.roi_mask_table.rows[0].pop('cond1')
    assert table._pooling_group(dict(field='f1', stim_name='chirp', motion_params_id=1), dict(pooling='cond1')) == \
        [dict(field='f1', stim_name='chirp'), dict(field='f1', stim_name='sine')]


def test_pooling_group_missing_detection_raises(monkeypatch):
    table, _ = _setup(monkeypatch, detected=(REF, P2, P4))
    with pytest.raises(ValueError, match='Populate MotionDetection'):
        table._pooling_group(dict(P2, motion_params_id=1), dict(pooling='cond1'))
    # other motion parameters do not count
    table, _ = _setup(monkeypatch)
    with pytest.raises(ValueError, match='Populate MotionDetection'):
        table._pooling_group(dict(P2, motion_params_id=2), dict(pooling='cond1'))


def test_rois_shifted_off_the_field(monkeypatch):
    """A large global shift moves ROIs out of the FOV: they keep their ids (no pixels left), the others are kept."""
    glob = (20, 0)
    table, key, row, parts, mask = _run(monkeypatch, glob=glob)
    ids = np.abs(roi_ids_from_mask(mask))
    assert [p['roi_id'] for p in parts] == list(ids)
    cent = roi_centroids(mask)
    out = cent[:, 0] + glob[0] > mask.shape[0] + 3
    inside = cent[:, 0] + glob[0] < mask.shape[0] - 5
    assert out.any() and inside.any()
    for p, o, i in zip(parts, out, inside):
        if o:
            assert p['n_px'] == 0 and p['weights'].size == 0 and -p['roi_id'] not in row['roi_mask']
        if i:
            assert p['n_px'] == p['n_px_ref'] and -p['roi_id'] in row['roi_mask']
    assert np.all(row['roi_mask'][:glob[0]] == 1)
    _, w, _ = table.get_weights(key)
    assert w.shape == (len(ids),) + mask.shape
    assert np.all(w[out] == 0)


def test_refined_field_mask_is_used(monkeypatch):
    _, mask = _mask_img()
    refined = mask.copy()
    dropped = roi_ids_from_mask(mask)[:3]
    refined[np.isin(refined, dropped)] = 1
    table, key, row, parts, _ = _run(monkeypatch, pres=REF, refined=refined)
    assert np.array_equal(table.get_field_mask(key), refined)
    assert np.array_equal(row['roi_mask'], refined)
    assert [p['roi_id'] for p in parts] == list(np.abs(roi_ids_from_mask(refined)))


def test_drawn_field_mask_without_refined_table(monkeypatch):
    table, mask = _setup(monkeypatch)
    assert np.array_equal(table.get_field_mask(dict(P3, motion_params_id=1)), mask)


def test_get_weights_without_rois(monkeypatch):
    table, _ = _setup(monkeypatch)
    table.rows = [dict(P2, motion_params_id=1, roi_mask=np.ones((5, 4), int))]
    ids, w, shifts = table.get_weights(dict(P2, motion_params_id=1))
    assert ids.shape == (0,) and w.shape == (0, 5, 4) and shifts.shape == (0, 2)


class _Proj:
    def __init__(self, name):
        self.name = name

    def proj(self):
        return self

    def __mul__(self, other):
        return ('join', self.name, other.name)


def test_key_source():
    fake = _Table(motion_detection_table=_Proj('det'), refined_roi_mask_table=None)
    assert fake.key_source.name == 'det'
    fake.refined_roi_mask_table = _Proj('refined')
    assert fake.key_source == ('join', 'det', 'refined')
    # unbound upstream table (abstract property of the template): None instead of an error
    assert _Table(refined_roi_mask_table=None).key_source is None
