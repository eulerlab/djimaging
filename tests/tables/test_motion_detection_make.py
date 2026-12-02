"""Motion tables (MotionParams, MotionReference, MotionDetection) on synthetic recordings with known motion,
with fake relations (no database) and a patched recording loader."""
import numpy as np
import pytest
from scipy import ndimage

from djimaging.tables.motion_correction import motion_detection as md
from djimaging.tables.motion_correction.motion_detection import (
    DEFAULT_MOTION_PARAMS, MotionDetectionTemplate, MotionParamsTemplate, MotionReferenceTemplate)
from djimaging.utils.scanm import read_utils
from tests.tables._fake_dj import FakeRel, InsertRecorder

NX = NY = 64
FS = 7.8125
NPIX = 2
PRES_PK = ['field', 'stim_name', 'condition']
FIELD_PK = ['field']


def _field_images(seed=0, n_cells=40):
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(NX), np.arange(NY), indexing='ij')
    ch0 = np.full((NX, NY), 100.)
    mask = np.ones((NX, NY), int)
    centers = []
    while len(centers) < n_cells:
        c = rng.uniform(6, 58, 2)
        if all(np.hypot(*(c - d)) > 7 for d in centers):
            centers.append(c)
    for i, (cx, cy) in enumerate(centers):
        r2 = (x - cx) ** 2 + (y - cy) ** 2
        ch0 += rng.uniform(150, 400) * np.exp(-r2 / (2 * 2.2 ** 2))
        mask[(r2 <= 2.3 ** 2) & (mask == 1)] = -(i + 1)
    ch1 = np.full((NX, NY), 50.)
    for a, b, w in ((0.6, 5, 1.0), (-0.4, 50, 1.3), (1.8, -40, 0.8)):
        d = np.abs(y - (a * x + b)) / np.sqrt(1 + a ** 2)
        ch1 += 600 * np.exp(-d ** 2 / (2 * w ** 2))
    return ch0, ch1, mask


def _shift(img, shift):
    return np.real(np.fft.ifft2(ndimage.fourier_shift(np.fft.fft2(img), shift)))


def _recording(disp, seed=1, noise=8.):
    """Stacks (x, y, t); content at reference position p is at p + disp[t]."""
    ch0_img, ch1_img, _ = _field_images()
    rng = np.random.default_rng(seed)
    n = len(disp)
    ch0 = np.empty((NX, NY, n), np.float32)
    ch1 = np.empty((NX, NY, n), np.float32)
    for i in range(n):
        ch0[:, :, i] = _shift(ch0_img, disp[i]) + rng.normal(0, noise, (NX, NY))
        ch1[:, :, i] = _shift(ch1_img, disp[i]) + rng.normal(0, noise, (NX, NY))
    ch0[:NPIX] = 3000.
    ch1[:NPIX] = 3000.
    return ch0, ch1


class _Rel(FakeRel, InsertRecorder):
    def __init__(self, row=None, **attrs):
        FakeRel.__init__(self, row, **attrs)
        InsertRecorder.__init__(self)


class _UserInfo:
    def __init__(self, functional=('wDataCh0',), all_ch=('wDataCh0', 'wDataCh1')):
        self.functional, self.all_ch = list(functional), list(all_ch)

    def __call__(self):
        return self

    def get_functional_ch_names(self, key):
        return self.functional

    def get_ch_names(self, key):
        return self.all_ch


class _Params(FakeRel):
    get_params = MotionParamsTemplate.get_params


class _Reference(_Rel):
    get_reference = MotionReferenceTemplate.get_reference
    make = MotionReferenceTemplate.make


class _Detection(_Rel):
    make = MotionDetectionTemplate.make
    get_motion = MotionDetectionTemplate.get_motion
    load_frames = MotionDetectionTemplate.load_frames


def _patch_loader(monkeypatch, stacks: dict, calls=None):
    """`read_utils.load_stacks` returning `stacks[filepath]` restricted to the requested channels."""

    def load_stacks(filepath, from_raw_data, ch_names):
        if calls is not None:
            calls.append((str(filepath), from_raw_data, tuple(ch_names)))
        ch0, ch1 = stacks[str(filepath)]
        return {n: s for n, s in (('wDataCh0', ch0), ('wDataCh1', ch1)) if n in ch_names}, {}

    monkeypatch.setattr(read_utils, 'load_stacks', load_stacks)


def _presentation(filepath='pres.h5', triggertimes=(5.,), npixartifact=NPIX):
    return FakeRel(dict(pres_data_file=filepath, npixartifact=npixartifact, triggertimes=np.array(triggertimes)),
                   ScanInfo=FakeRel(dict(scan_frequency=FS)), _filepath_store=None, primary_key=PRES_PK)


def _roi_mask_table(mask):
    return FakeRel(dict(field='f1', stim_name='chirp', condition='ctrl', roi_mask=mask), primary_key=FIELD_PK)


def _params(**params):
    return _Params(dict(motion_params_id=1, motion_params=params))


def _reference(monkeypatch, userinfo=None, **params):
    ch0, ch1 = _recording(np.zeros((96, 2)), seed=0)
    _, _, mask = _field_images()
    _patch_loader(monkeypatch, {'ref.h5': (ch0, ch1)})
    table = _Reference(motion_params_table=_params(**params), roi_mask_table=_roi_mask_table(mask),
                       presentation_table=_presentation('ref.h5'), userinfo_table=userinfo or _UserInfo(),
                       raw_params_table=FakeRel(dict(from_raw_data=False)))
    table.make(dict(field='f1', motion_params_id=1))
    return table, mask


# ---- module-level helpers ----

def test_motion_channel_names():
    assert md.motion_channel_names(_UserInfo(), {}) == ('wDataCh0', 'wDataCh1')
    assert md.motion_channel_names(_UserInfo(all_ch=('wDataCh0',)), {}) == ('wDataCh0', None)
    # the structural channel is the first channel that is not functional, even if listed first
    ui = _UserInfo(functional=('wDataCh1',), all_ch=('wDataCh2', 'wDataCh0', 'wDataCh1'))
    assert md.motion_channel_names(ui, {}) == ('wDataCh1', 'wDataCh2')


@pytest.mark.parametrize('structural', [True, False])
def test_load_presentation_channels(monkeypatch, structural):
    ch0 = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    calls = []
    _patch_loader(monkeypatch, {'pres.h5': (ch0, ch0 + 100)}, calls)
    data = md.load_presentation_channels(_presentation(triggertimes=[1., 2.], npixartifact=np.int64(3)), _UserInfo(),
                                         FakeRel(dict(from_raw_data=True)), dict(field='f1'), structural=structural)
    assert calls == [('pres.h5', True, ('wDataCh0', 'wDataCh1') if structural else ('wDataCh0',))]
    assert data['ch0'].dtype == np.float32 and np.array_equal(data['ch0'], ch0)
    if structural:
        assert data['ch1'].dtype == np.float32 and np.array_equal(data['ch1'], ch0 + 100)
    else:
        assert data['ch1'] is None
    assert type(data['fs']) is float and data['fs'] == FS
    assert type(data['npixartifact']) is int and data['npixartifact'] == 3
    np.testing.assert_array_equal(data['triggertimes'], [1., 2.])


def test_load_presentation_channels_without_structural_channel(monkeypatch):
    ch0 = np.ones((2, 3, 4))
    _patch_loader(monkeypatch, {'pres.h5': (ch0, None)})
    data = md.load_presentation_channels(_presentation(), _UserInfo(all_ch=('wDataCh0',)),
                                         FakeRel(dict(from_raw_data=False)), {}, structural=True)
    assert data['ch1'] is None


def test_load_presentation_channels_missing_structural_channel_in_file(monkeypatch):
    """One-channel recordings: the reader warns and fills the channel with zeros; motion uses no structural channel."""
    import warnings
    ch0 = np.arange(24, dtype=np.float32).reshape(2, 3, 4)

    def load_stacks(filepath, from_raw_data, ch_names):
        warnings.warn('Failed to load channel=wDataCh1 for x.smp with error: list index out of range')
        return {'wDataCh0': ch0, 'wDataCh1': np.zeros_like(ch0)}, {}

    monkeypatch.setattr(read_utils, 'load_stacks', load_stacks)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        data = md.load_presentation_channels(_presentation(), _UserInfo(), FakeRel(dict(from_raw_data=True)), {},
                                             structural=True)
    assert data['ch1'] is None
    np.testing.assert_array_equal(data['ch0'], ch0)


def test_reference_pres_key_selects_presentation_primary_key():
    roi_mask_table = FakeRel(dict(field='f1', stim_name='chirp', condition='ctrl', roi_mask=np.ones((2, 2)),
                                  pres_data_file='x.h5'))
    key = md.reference_pres_key(roi_mask_table, FakeRel(primary_key=PRES_PK), dict(field='f1'))
    assert key == dict(field='f1', stim_name='chirp', condition='ctrl')


def test_xcorr_kws():
    assert md._xcorr_kws(DEFAULT_MOTION_PARAMS) == dict(max_shift=8, whiten=0.5, smooth_sigma=1., upsample=20)


@pytest.mark.parametrize('x, expected', [(None, None), (np.nan, None), (np.inf, None), (-np.inf, None),
                                         (np.float32(0.25), 0.25), (1, 1.0), (np.float64(-2.5), -2.5)])
def test_finite_or_none(x, expected):
    out = md._finite_or_none(x)
    assert out == expected
    if expected is not None:
        assert type(out) is float


def test_fill_only():
    ch0 = np.arange(2 * 4 * 3, dtype=float).reshape(2, 4, 3).transpose(1, 0, 2)  # (x=4, y=2, t=3)
    ch0[:2] = 1000.
    c0, c1, info = md._fill_only(dict(ch0=ch0, ch1=None, npixartifact=2))
    assert c1 is None
    assert info == dict(npixartifact=2, k_bleed=0., art_mask=None)
    assert not np.any(c0 == 1000.)
    np.testing.assert_array_equal(c0[2:], ch0[2:])
    c0, c1, _ = md._fill_only(dict(ch0=ch0, ch1=ch0 + 1, npixartifact=2))
    np.testing.assert_array_equal(c1, c0 + 1)


# ---- MotionParams ----

def test_motion_params_get_params_fills_defaults():
    params = _params(max_shift=3, pooling='presentation').get_params(dict(motion_params_id=1))
    assert params == {**DEFAULT_MOTION_PARAMS, 'max_shift': 3, 'pooling': 'presentation'}


def test_motion_params_add():
    table = _Rel()
    MotionParamsTemplate.add(table, motion_params_id=2, max_shift=4)
    assert table.inserted == [dict(motion_params_id=2, motion_params={**DEFAULT_MOTION_PARAMS, 'max_shift': 4})]
    with pytest.raises(ValueError, match='Unknown'):
        MotionParamsTemplate.add(table, foo=1)
    with pytest.raises(ValueError, match='pooling'):
        MotionParamsTemplate.add(table, pooling='field')


def test_key_source_without_bound_tables_is_none():
    # the class attribute is resolved by DataJoint, so call the property's getter directly
    ref_key_source = MotionReferenceTemplate.__dict__['key_source'].fget
    det_key_source = MotionDetectionTemplate.__dict__['key_source'].fget
    assert ref_key_source(_Reference(roi_mask_table=None, motion_params_table=None)) is None
    assert det_key_source(_Detection(presentation_table=None, motion_reference_table=None)) is None


# ---- MotionReference ----

def test_motion_reference_make_and_get_reference(monkeypatch):
    table, mask = _reference(monkeypatch)
    row = table.inserted[0]
    assert row['field'] == 'f1' and row['motion_params_id'] == 1
    for name in ('ref_ch0', 'ref_ch0_a', 'ref_ch0_b', 'ref_ch1', 'ref_ch1_a', 'ref_ch1_b'):
        assert row[name].shape == (NX, NY) and row[name].dtype == np.float32 and np.all(np.isfinite(row[name]))
    assert row['npixartifact_qc'] >= NPIX
    # the reference is in the raw frame of the (motionless) recording: cells where the mask is
    ch0_img = _field_images()[0]
    assert np.corrcoef(row['ref_ch0'][NPIX + 2:].ravel(), ch0_img[NPIX + 2:].ravel())[0, 1] > 0.98

    table.rows = [row]
    ref = table.get_reference(dict(field='f1'))
    np.testing.assert_array_equal(ref['ch0'], row['ref_ch0'])
    np.testing.assert_array_equal(ref['ch1_halves'][1], row['ref_ch1_b'])
    assert type(ref['npixartifact']) is int
    assert ref['art_mask'] is None or ref['art_mask'].dtype == bool


def test_motion_reference_without_structural_channel_or_cleaning(monkeypatch):
    table, _ = _reference(monkeypatch, userinfo=_UserInfo(all_ch=('wDataCh0',)), clean_structural=False)
    row = table.inserted[0]
    assert row['ref_ch1'] is None and row['ref_ch1_a'] is None and row['ref_ch1_b'] is None
    assert row['art_mask'] is None and row['k_bleed'] == 0. and row['npixartifact_qc'] == NPIX
    table.rows = [row]
    ref = table.get_reference({})
    assert ref['ch1'] is None and ref['ch1_halves'] is None and ref['art_mask'] is None


# ---- MotionDetection ----

def _detection(monkeypatch, disp, triggertimes=(5.,), **params):
    ref_table, mask = _reference(monkeypatch, **params)
    ref_table.rows = list(ref_table.inserted)
    ch0, ch1 = _recording(disp, seed=3)
    _patch_loader(monkeypatch, {'pres.h5': (ch0, ch1)})
    table = _Detection(motion_reference_table=ref_table, roi_mask_table=_roi_mask_table(mask),
                       presentation_table=_presentation('pres.h5', triggertimes=triggertimes),
                       userinfo_table=_UserInfo(), raw_params_table=FakeRel(dict(from_raw_data=False)))
    key = dict(field='f1', stim_name='noise', condition='ctrl', motion_params_id=1)
    table.make(key)
    return table, key, mask


def test_motion_detection_constant_offset(monkeypatch):
    shift = np.array([1.5, -1.0])
    table, key, mask = _detection(monkeypatch, np.tile(shift, (96, 1)))
    row = table.inserted[0]
    n_bins = 96 // DEFAULT_MOTION_PARAMS['shift_bin_frames']
    assert row['n_frames'] == 96 and row['bin_frames'] == DEFAULT_MOTION_PARAMS['shift_bin_frames']
    assert row['disp_bins'].shape == (n_bins, 2) and row['slow_bins'].shape == (n_bins, 2)
    np.testing.assert_allclose(np.median(row['disp_bins'], axis=0), shift, atol=0.15)
    np.testing.assert_allclose(row['slow_bins'], np.broadcast_to(shift, (n_bins, 2)), atol=0.25)
    assert row['stim_onset'] == 5.
    assert row['slow_range_px'] < 0.3 and row['fast_rms_px'] < 0.3 and row['fast_frac'] == 0.
    # after global correction the ROIs are where the field mask says
    n_rois = len(np.unique(mask[mask < 0]))
    assert row['roi_shifts_meas'].shape == (n_rois, 2) and row['roi_shift_quality'].shape == (n_rois,)
    np.testing.assert_allclose(np.median(np.abs(row['roi_shifts_meas']), axis=0), 0., atol=0.3)
    edges = row['z_bin_edges']
    assert edges[0] == 0 and edges[-1] == 96
    assert len(row['z_self_ch0']) == len(edges) - 1 and len(row['z_self_ch1']) == len(edges) - 1
    for name in ('z_rec_ref_ch0', 'z_rec_ref_ch1'):
        assert row[name] is None or type(row[name]) is float

    table.rows = [row]
    motion = table.get_motion(key)
    assert motion.n_frames == 96 and motion.disp_bins.dtype == float
    np.testing.assert_allclose(motion.slow_frames.mean(axis=0), shift, atol=0.25)
    frames = table.load_frames(key)
    assert frames['raw'].shape == frames['reg'].shape == (NX, NY, 96) and frames['fs'] == FS
    assert not np.any(frames['raw'] >= 3000.)  # artifact lines filled


def test_motion_detection_summaries_ignore_motion_before_stimulus_onset(monkeypatch):
    disp = np.zeros((128, 2))
    disp[:40, 0] = 3.  # focus adjusted before the stimulus started at frame 40
    onset = 40 / FS
    table, _, _ = _detection(monkeypatch, disp, triggertimes=(onset, onset + 2.))
    row = table.inserted[0]
    assert row['stim_onset'] == pytest.approx(onset)
    # the step at onset is corrected (split smoothing) and not counted in the summaries
    np.testing.assert_allclose(row['slow_bins'][:8, 0], 3., atol=0.3)
    np.testing.assert_allclose(row['slow_bins'][12:, 0], 0., atol=0.3)
    assert row['slow_range_px'] < 0.3 and row['fast_frac'] == 0.


def test_motion_detection_without_triggers_uses_all_bins(monkeypatch):
    disp = np.zeros((128, 2))
    disp[:40, 0] = 3.
    table, _, _ = _detection(monkeypatch, disp, triggertimes=())
    row = table.inserted[0]
    assert row['stim_onset'] is None
    assert row['slow_range_px'] > 1.  # the step is in the summaries without an onset


def test_motion_detection_fast_jitter_is_flagged(monkeypatch):
    disp = np.zeros((128, 2))
    disp[64:72, 1] = 2.  # two bins of fast motion after onset
    table, _, _ = _detection(monkeypatch, disp, triggertimes=(1.,))
    row = table.inserted[0]
    n_bins = 128 // 4
    assert row['fast_frac'] == pytest.approx(2 / n_bins, abs=1.01 / n_bins)
    assert row['fast_rms_px'] > 0.2
