"""RefinedRoiMask on synthetic recordings with known slow motion (fake relations, no database, patched recording
loader): reference condition selection, pooling of the registered means, refinement on/off, ROI ids, mask dtype and
orientation, empty masks."""
import matplotlib
import numpy as np
import pytest
from scipy import ndimage

from djimaging.tables.motion_correction import refined_roi_mask as rrm
from djimaging.tables.motion_correction.motion_detection import DEFAULT_MOTION_PARAMS
from djimaging.tables.motion_correction.refined_roi_mask import RefinedRoiMaskTemplate as T
from djimaging.utils.motion import roi_ids_from_mask
from djimaging.utils.motion.image_utils import register_stack
from djimaging.utils.motion.refine import refine_roi_mask
from djimaging.utils.motion.registration import MotionEstimate
from tests.tables._fake_dj import FakeRel, FilterRel
from tests.tables.test_motion_detection_make import _field_images, _shift

PRES_PK = ['field', 'stim_name', 'cond1']
REF = dict(field='f1', stim_name='noise', cond1='control')
P2 = dict(field='f1', stim_name='chirp', cond1='control')
P3 = dict(field='f1', stim_name='chirp', cond1='drug')
OTHER = dict(field='f2', stim_name='noise', cond1='control')
KEY = dict(field='f1', motion_params_id=1)


class _Det(FilterRel):
    def get_motion(self, key):
        row = (self & key).fetch1()
        slow = np.tile(np.asarray(row['slow'], float), (2, 1))
        n = row['n_frames']
        return MotionEstimate(bin_frames=n // 2, bin_centers=np.array([0., n - 1.]), disp_bins=slow, slow_bins=slow,
                              n_frames=n)


class _Table(FilterRel):
    make = T.make
    reference_condition_keys = T.reference_condition_keys
    get_mask = T.get_mask
    plot1 = T.plot1
    key_source = T.__dict__['key_source']  # getattr(T, 'key_source') is evaluated by DataJoint's metaclass


def _drawn_mask():
    """Field mask with non-contiguous ids; some ROIs drawn too large (dilated), some too small (eroded)."""
    img, _, true_mask = _field_images()
    ids = roi_ids_from_mask(true_mask)
    drawn = np.where(true_mask < 0, 1, true_mask)
    for i, rid in enumerate(ids):
        m = true_mask == rid
        if i % 3 == 0:
            m = ndimage.binary_dilation(m) & ~((true_mask < 0) & (true_mask != rid))
        drawn[m & (drawn == 1)] = 3 * rid - 1
    return img, drawn


def _setup(monkeypatch, shifts=None, n_frames=None, npix=None, npix_ref=0, params=None, mask=None,
           presentations=(REF, P2, P3, OTHER), detected=(REF, P2, P3, OTHER), pres_pk=PRES_PK, ref_pres=REF):
    """Presentations whose functional content is displaced by ``shifts[name]`` (constant slow motion)."""
    img, drawn = _drawn_mask()
    mask = drawn if mask is None else mask
    shifts = shifts or {}
    n_frames = n_frames or {}
    npix = npix or {}

    def name(p):
        return (p['field'], p['stim_name'], p.get('cond1'))

    def proj(p):
        return {k: p[k] for k in pres_pk}

    det_rows = [dict(proj(p), motion_params_id=1, npixartifact_qc=npix.get(name(p), 0),
                     slow=shifts.get(name(p), (0., 0.)), n_frames=n_frames.get(name(p), 6)) for p in detected]
    all_params = {**DEFAULT_MOTION_PARAMS, **(params or {})}
    ref_tab = FilterRel(dict(field='f1', motion_params_id=1, npixartifact_qc=npix_ref),
                        motion_params_table=FakeRel(get_params=lambda key: all_params))
    det = _Det(rows=det_rows, primary_key=pres_pk + ['motion_params_id'], motion_reference_table=ref_tab,
               roi_mask_table=FilterRel(dict(proj(ref_pres), roi_mask=mask), primary_key=['field']),
               presentation_table=FilterRel(rows=[proj(p) for p in presentations], primary_key=pres_pk),
               userinfo_table=None, raw_params_table=None)
    loaded = []

    def load(pres_tab, userinfo, raw_params, key, structural):
        assert structural is False
        loaded.append(key)
        nm = (key['field'], key['stim_name'], key.get('cond1'))
        s = np.asarray(shifts.get(nm, (0., 0.)), float)
        frame = _shift(img, s) if np.any(s) else img
        return dict(ch0=np.repeat(frame[:, :, None], n_frames.get(nm, 6), axis=2).astype(np.float32))

    monkeypatch.setattr(rrm, 'load_presentation_channels', load)
    table = _Table(motion_detection_table=det, Roi=FilterRel(), primary_key=['field', 'motion_params_id'])
    return table, img, mask, loaded


def _run(monkeypatch, **kws):
    table, img, mask, loaded = _setup(monkeypatch, **kws)
    table.make(dict(KEY))
    assert len(table.inserted) == 1
    return table, table.inserted[0], table.Roi.inserted, img, mask, loaded


def test_reference_condition_keys_selects_cond1_of_mask_presentation(monkeypatch):
    table, *_ = _setup(monkeypatch)
    assert table.reference_condition_keys(dict(KEY)) == [REF, P2]
    # mask drawn on the drug presentation: the drug condition is the reference condition
    table, *_ = _setup(monkeypatch, ref_pres=P3)
    assert table.reference_condition_keys(dict(KEY)) == [P3]


def test_reference_condition_keys_without_cond1(monkeypatch):
    pk = ['field', 'stim_name']
    pres = (REF, dict(field='f1', stim_name='chirp'), dict(field='f1', stim_name='sine'), OTHER)
    table, *_ = _setup(monkeypatch, pres_pk=pk, presentations=pres, detected=pres)
    assert table.reference_condition_keys(dict(KEY)) == [
        dict(field='f1', stim_name='noise'), dict(field='f1', stim_name='chirp'), dict(field='f1', stim_name='sine')]


def test_reference_condition_keys_missing_detection_raises(monkeypatch):
    table, *_ = _setup(monkeypatch, detected=(REF, P3))
    with pytest.raises(ValueError, match='Populate MotionDetection'):
        table.reference_condition_keys(dict(KEY))
    # detections with other motion parameters do not count
    table, *_ = _setup(monkeypatch)
    with pytest.raises(ValueError, match='Populate MotionDetection'):
        table.reference_condition_keys(dict(field='f1', motion_params_id=2))


def test_make_pools_registered_means_of_reference_condition(monkeypatch):
    shifts = {('f1', 'noise', 'control'): (0., 0.), ('f1', 'chirp', 'control'): (2., -1.),
              ('f1', 'chirp', 'drug'): (5., 5.)}
    table, row, parts, img, mask, loaded = _run(monkeypatch, shifts=shifts, n_frames={('f1', 'chirp', 'control'): 4})
    # only the presentations of the reference condition are loaded and pooled
    assert [(k['stim_name'], k['cond1'], k['motion_params_id']) for k in loaded] == \
        [('noise', 'control', 1), ('chirp', 'control', 1)]
    assert row['n_presentations'] == 2 and isinstance(row['n_presentations'], int)
    ref_img = row['ref_img']
    assert ref_img.shape == img.shape and ref_img.dtype == np.float32
    # registration undoes the motion: the pooled mean is the unshifted image (shifted-in edge excluded)
    inner = (slice(3, -3), slice(3, -3))
    assert np.allclose(ref_img[inner], img[inner], rtol=1e-4, atol=1e-2)
    assert np.all(np.isfinite(ref_img))  # the reference presentation covers the edge
    # frame-weighted pooling at the edge where only the reference presentation is valid
    reg = register_stack(np.repeat(_shift(img, (2., -1.))[:, :, None], 4, axis=2), np.tile([2., -1.], (4, 1)))
    assert np.isnan(reg[-1, 0, 0]) and ref_img[-1, 0] == pytest.approx(img[-1, 0], rel=1e-5)


def test_make_refines_mask_and_keeps_roi_ids(monkeypatch):
    table, row, parts, img, mask, _ = _run(monkeypatch)
    refined = row['roi_mask']
    assert refined.shape == mask.shape and refined.dtype == mask.dtype
    ids = roi_ids_from_mask(mask)
    assert np.array_equal(roi_ids_from_mask(refined), ids)  # no ROI added, removed or relabelled
    assert [p['roi_id'] for p in parts] == list(np.abs(ids))
    assert all(isinstance(p['roi_id'], int) for p in parts)
    for rid, p in zip(ids, parts):
        assert p['n_px_orig'] == int((mask == rid).sum())
        assert p['n_px'] == int((refined == rid).sum())
        assert p['n_px'] == p['n_px_orig'] + p['n_added'] - p['n_removed']
        assert np.isfinite(p['contrast'])
        assert p['status'] in ('refined', 'unchanged', 'low_contrast', 'too_small')
    n_refined = sum(p['status'] == 'refined' for p in parts)
    assert row['n_rois_refined'] == n_refined > 0 and isinstance(row['n_rois_refined'], int)
    # the dilated (too large) ROIs shrink towards the cell, background stays background
    assert sum(p['n_removed'] > 0 for p in parts) > 0
    assert np.all(refined[mask > 0][refined[mask > 0] > 0] == mask[mask > 0][refined[mask > 0] > 0])
    # the same result as refining the pooled image directly
    expected, _ = refine_roi_mask(row['ref_img'], mask, 0)
    assert np.array_equal(refined, expected)
    assert np.array_equal(table.get_mask(dict(KEY)), refined)


def test_mask_orientation_is_kept_for_non_square_fields(monkeypatch):
    """A non-square (x, y) mask and its image keep their orientation through make."""
    img, drawn = _drawn_mask()
    mask = drawn[:, :40].copy()

    table, _, _, _ = _setup(monkeypatch, mask=mask)

    def load(pres_tab, userinfo, raw_params, key, structural):
        return dict(ch0=np.repeat(img[:, :40, None], 6, axis=2).astype(np.float32))

    monkeypatch.setattr(rrm, 'load_presentation_channels', load)
    table.make(dict(KEY))
    row = table.inserted[0]
    assert row['roi_mask'].shape == mask.shape == row['ref_img'].shape
    assert np.allclose(row['ref_img'], img[:, :40], rtol=1e-5)
    assert np.array_equal(roi_ids_from_mask(row['roi_mask']), roi_ids_from_mask(mask))


def test_refinement_disabled_keeps_drawn_mask(monkeypatch):
    table, row, parts, img, mask, _ = _run(monkeypatch, params=dict(refine_mask=False))
    assert np.array_equal(row['roi_mask'], mask) and row['roi_mask'] is not mask
    assert row['n_rois_refined'] == 0
    ids = roi_ids_from_mask(mask)
    assert [p['roi_id'] for p in parts] == list(np.abs(ids))
    for rid, p in zip(ids, parts):
        n = int((mask == rid).sum())
        assert (p['n_px_orig'], p['n_px'], p['n_added'], p['n_removed']) == (n, n, 0, 0)
        assert np.isnan(p['contrast']) and p['status'] == 'unchanged'


def test_refine_params_and_max_artifact_lines_passed(monkeypatch):
    calls = []

    def spy(img, roi_mask, npixartifact, **kws):
        calls.append((npixartifact, kws))
        return refine_roi_mask(img, roi_mask, npixartifact, **kws)

    params = dict(refine_max_px=2, refine_rel_thresh=0.3, refine_min_contrast=1.5, refine_min_keep_frac=0.7,
                  refine_grow=False)
    table, *_ = _setup(monkeypatch, params=params, npix_ref=1, npix={('f1', 'chirp', 'control'): 3,
                                                                     ('f1', 'chirp', 'drug'): 9})
    monkeypatch.setattr(rrm, 'refine_roi_mask', spy)
    table.make(dict(KEY))
    # the largest artifact of the pooled presentations (not of the other condition) is protected
    assert calls == [(3, dict(max_px=2, rel_thresh=0.3, min_contrast=1.5, min_keep_frac=0.7, grow=False))]


def _empty_patch(img, mask):
    """Slices of the dimmest 3x3 patch without ROIs (no cell there)."""
    best = None
    for x in range(2, img.shape[0] - 5):
        for y in range(2, img.shape[1] - 5):
            sl = (slice(x, x + 3), slice(y, y + 3))
            ring = (slice(x - 2, x + 5), slice(y - 2, y + 5))
            if np.all(mask[ring] > 0) and (best is None or img[ring].max() < best[0]):
                best = (img[ring].max(), sl)
    assert best[0] < 120  # background is 100, cells add 150-400
    return best[1]


def test_low_contrast_roi_kept_as_drawn(monkeypatch):
    """A ROI drawn on empty background keeps its drawn pixels and gets status 'low_contrast'."""
    img, drawn = _drawn_mask()
    mask = drawn.copy()
    mask[_empty_patch(img, drawn)] = -999
    table, row, parts, *_ = _run(monkeypatch, mask=mask)
    p = [p for p in parts if p['roi_id'] == 999][0]
    assert p['status'] == 'low_contrast' and p['n_px'] == p['n_px_orig'] == 9
    assert np.array_equal(row['roi_mask'] == -999, mask == -999)


def test_empty_mask(monkeypatch):
    img, drawn = _drawn_mask()
    mask = np.ones_like(drawn)
    table, row, parts, *_ = _run(monkeypatch, mask=mask)
    assert np.array_equal(row['roi_mask'], mask)
    assert row['n_rois_refined'] == 0 and parts == []
    table, row, parts, *_ = _run(monkeypatch, mask=mask, params=dict(refine_mask=False))
    assert np.array_equal(row['roi_mask'], mask) and parts == []


class _Proj:
    def proj(self):
        return 'projected'


def test_key_source():
    assert _Table(motion_detection_table=FakeRel(motion_reference_table=_Proj())).key_source == 'projected'
    # unbound upstream table (abstract property of the template): None instead of an error
    assert _Table().key_source is None


def test_plot1(monkeypatch):
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    img, drawn = _drawn_mask()
    mask = drawn.copy()
    mask[_empty_patch(img, drawn)] = -999
    table, row, parts, *_ = _run(monkeypatch, mask=mask)
    assert any(p['status'] == 'low_contrast' for p in parts)

    class _RoiPart(FilterRel):
        def __and__(self, other):  # string restriction on status
            if isinstance(other, str):
                return self._copy([r for r in self.rows if r['status'] in ('low_contrast', 'too_small')])
            return super().__and__(other)

    table.Roi = _RoiPart(rows=parts)
    monkeypatch.setattr(plt, 'show', lambda: None)
    table.plot1(dict(KEY))
    ax = plt.gcf().axes[0]
    assert 'cyan' in ax.get_title()
    plt.close('all')


@pytest.mark.xfail(strict=True, reason="BUG: make inserts contrast=NaN (refine_mask=False) into the NOT NULL "
                                       "float32 attribute Roi.contrast; DataJoint sends NaN as DEFAULT -> insert fails")
def test_nan_contrast_insertable(monkeypatch):
    """DataJoint 2 inserts a NaN numeric value as SQL DEFAULT (NULL); an attribute without a default is NOT NULL, so
    MySQL (strict mode) rejects the row. Every attribute that make() can fill with NaN must be nullable."""
    table, row, parts, *_ = _run(monkeypatch, params=dict(refine_mask=False))
    assert any(np.isnan(p['contrast']) for p in parts)
    definition = T.Roi.__dict__['definition'].fget(None)
    line = [ln for ln in definition.splitlines() if ln.strip().startswith('contrast')][0]
    assert line.replace(' ', '').startswith('contrast=null:')
