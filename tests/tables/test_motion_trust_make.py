"""MotionTrust on synthetic recordings with known motion (fake relations, no database, patched recording loader).

Reuses the synthetic field and MotionDetection setup of ``test_motion_detection_make``."""
import numpy as np
import pytest

from djimaging.tables.motion_correction import motion_trust as mt
from djimaging.tables.motion_correction.motion_trust import MotionTrustTemplate
from djimaging.utils.motion import roi_ids_from_mask
from tests.tables._fake_dj import FakeRel, InsertRecorder
from tests.tables.test_motion_detection_make import _detection, _Rel


class _MaskTable(FakeRel):
    """MotionRoiMask stand-in: field mask and per-ROI shifts (roi_id positive, as MotionRoiMask stores it)."""

    def __init__(self, det, mask, shifts=None, roi_ids=None):
        super().__init__(motion_detection_table=det)
        self.mask = mask
        self.roi_ids = np.abs(roi_ids_from_mask(mask)) if roi_ids is None else np.asarray(roi_ids)
        self.shifts = np.zeros((len(self.roi_ids), 2)) if shifts is None else np.asarray(shifts, float)

    def get_field_mask(self, key):
        return self.mask

    def get_weights(self, key):
        return self.roi_ids, None, self.shifts


class _Parts(InsertRecorder):
    def __init__(self):
        super().__init__()
        self.parts = []

    def __call__(self):
        return self

    def insert(self, rows):
        self.parts.extend(dict(r) for r in rows)


class _Trust(_Rel):
    make = MotionTrustTemplate.make
    valid_repeats = MotionTrustTemplate.valid_repeats


def _trust(monkeypatch, disp, triggertimes=(1.,), ntrigger_rep=1, z_self_ch1='keep', mask_kws=None):
    det, key, mask = _detection(monkeypatch, disp, triggertimes=triggertimes)
    det.rows = list(det.inserted)
    if z_self_ch1 != 'keep':
        det.rows[0]['z_self_ch1'] = z_self_ch1
    parts = _Parts()
    table = _Trust(motion_roi_mask_table=_MaskTable(det, mask, **(mask_kws or {})),
                   stimulus_table=FakeRel(dict(ntrigger_rep=ntrigger_rep)), Roi=parts)
    table.make(key)
    return table, parts, key, mask


@pytest.mark.parametrize('x, expected', [(np.nan, None), (np.float32(0.5), 0.5), (np.float64(-2.), -2.), (0, 0.)])
def test_none_if_nan(x, expected):
    out = mt._none_if_nan(x)
    assert out == expected
    if expected is not None:
        assert type(out) is float


def test_key_source_without_bound_table_is_none():
    key_source = MotionTrustTemplate.__dict__['key_source'].fget
    assert key_source(_Trust(motion_roi_mask_table=None)) is None


def test_motion_trust_still_recording_is_trusted(monkeypatch):
    n = 128
    table, parts, key, mask = _trust(monkeypatch, np.zeros((n, 2)))
    row = table.inserted[0]
    n_rois = len(roi_ids_from_mask(mask))
    edges = row['bin_edges']
    nb = len(edges) - 1
    assert edges[0] == 0 and edges[-1] == n
    assert row['fast'].shape == (nb,) and row['fast'].dtype == np.float32
    np.testing.assert_allclose(row['fast'], 0., atol=0.3)
    assert row['stim_onset'] == 1.
    assert row['rep_starts'] is None and row['dz_rep'] is None  # no repeats
    assert row['trust_median'] > 0.9 and row['frac_low'] < 0.1 and row['n_rois_flagged'] <= 2
    assert type(row['trust_median']) is float and type(row['n_rois_flagged']) is int
    assert row['trust_thresh'] == pytest.approx(0.7) and row['dz_thresh_um'] == pytest.approx(3.)
    if row['dz_um'] is not None:
        assert row['dz_um'].shape == (nb,) and row['dz_um'].dtype == np.float32
        assert type(row['dz_max_um']) is float and 0 <= row['frac_dz_high'] <= 1

    assert len(parts.parts) == n_rois
    assert [p['roi_id'] for p in parts.parts] == sorted(np.abs(roi_ids_from_mask(mask)).tolist())
    for p in parts.parts:
        assert p['field'] == 'f1' and p['roi_id'] > 0
        for name in ('trust', 'res_shift', 'coverage', 'corr_self'):
            assert p[name].shape == (nb,) and p[name].dtype == np.float32
        assert np.all((p['trust'] >= 0) & (p['trust'] <= 1))
        assert p['trust_rep'] is None
        assert p['match_corr'] is None or type(p['match_corr']) is float
        for name in ('match_shift_x', 'match_shift_y'):
            assert p[name] is None or abs(p[name]) < 1.
    np.testing.assert_allclose(np.median([p['trust_median'] for p in parts.parts]), row['trust_median'], atol=0.05)


def test_motion_trust_fast_jitter_lowers_trust_in_its_bins(monkeypatch):
    n = 128
    disp = np.zeros((n, 2))
    disp[64:80:2, 1] = 2.5  # fast (frame to frame) jitter, not corrected by the slow registration
    table, parts, _, _ = _trust(monkeypatch, disp)
    row = table.inserted[0]
    edges = row['bin_edges']
    jitter_bins = (edges[:-1] < 80) & (edges[1:] > 64)
    assert jitter_bins.any() and not jitter_bins.all()
    assert row['fast'][jitter_bins].max() > 0.8
    assert row['fast'][~jitter_bins].max() < 0.5
    trust = np.stack([p['trust'] for p in parts.parts])
    assert np.median(trust[:, jitter_bins]) < np.median(trust[:, ~jitter_bins]) - 0.1


def test_motion_trust_repeats_and_valid_repeats(monkeypatch):
    n = 128
    # 4 repeats of 2 triggers each, the first starting at 1 s; recording lasts n / FS = 16.4 s
    triggertimes = 1. + np.arange(8) * 1.75
    disp = np.zeros((n, 2))
    disp[96:112:2, 0] = 3.  # jitter in the last repeat (starts at 11.5 s = frame ~90, ends ~104)
    table, parts, key, _ = _trust(monkeypatch, disp, triggertimes=triggertimes, ntrigger_rep=2)
    row = table.inserted[0]
    np.testing.assert_allclose(row['rep_starts'], triggertimes[::2])
    for p in parts.parts:
        assert p['trust_rep'].shape == (4,) and p['trust_rep'].dtype == np.float32
    if row['dz_um'] is not None:
        assert row['dz_rep'].shape == (4,) and row['dz_rep'].dtype == np.float32

    _get_primary_key_patch(monkeypatch)
    table.rows = [row]
    table.Roi = _RoiRel(rows=parts.parts)
    valid = table.valid_repeats(key, dz_thresh_um=np.inf)
    assert sorted(valid) == [p['roi_id'] for p in parts.parts]
    for p in parts.parts:
        np.testing.assert_array_equal(valid[p['roi_id']], p['trust_rep'] >= row['trust_thresh'])
    ok = np.stack(list(valid.values()))
    assert ok[:, :3].mean() > 0.9  # calm repeats kept
    assert ok[:, 3].mean() < ok[:, :3].mean()  # jittery repeat dropped for more ROIs

    # every repeat is dropped if the plane changes too much; thresholds can be overridden
    table.rows = [dict(row, dz_rep=np.array([0., 5., 0., np.nan], np.float32))]
    valid = table.valid_repeats(key, trust_thresh=0.)
    for v in valid.values():
        np.testing.assert_array_equal(v, [True, False, True, True])  # unknown z (NaN) counts as ok


class _RoiRel(FakeRel):
    def to_dicts(self, order_by=None):
        rows = [dict(r) for r in self.rows]
        return sorted(rows, key=lambda r: r[order_by]) if order_by else rows


def _get_primary_key_patch(monkeypatch):
    monkeypatch.setattr(mt, 'get_primary_key', lambda table, key: key)


def test_valid_repeats_without_repeats_uses_median_trust(monkeypatch):
    _get_primary_key_patch(monkeypatch)
    table = _Trust(dict(trust_thresh=0.7, dz_thresh_um=3., dz_rep=None))
    table.Roi = _RoiRel(rows=[dict(roi_id=2, trust_rep=None, trust_median=0.5),
                              dict(roi_id=1, trust_rep=None, trust_median=0.7)])
    valid = table.valid_repeats({})
    assert list(valid) == [1, 2]
    np.testing.assert_array_equal(valid[1], [True])
    np.testing.assert_array_equal(valid[2], [False])
    valid = table.valid_repeats({}, trust_thresh=0.4)
    assert valid[2].tolist() == [True]


def test_valid_repeats_with_repeats(monkeypatch):
    _get_primary_key_patch(monkeypatch)
    table = _Trust(dict(trust_thresh=0.7, dz_thresh_um=3., dz_rep=np.array([0., 4., np.nan])))
    table.Roi = _RoiRel(rows=[dict(roi_id=1, trust_rep=np.array([0.9, 0.9, 0.6]), trust_median=0.9)])
    np.testing.assert_array_equal(table.valid_repeats({})[1], [True, False, False])
    np.testing.assert_array_equal(table.valid_repeats({}, dz_thresh_um=5.)[1], [True, True, False])
    table.rows[0]['dz_rep'] = None
    np.testing.assert_array_equal(table.valid_repeats({}, trust_thresh=0.5)[1], [True, True, True])


def test_motion_trust_without_structural_z(monkeypatch):
    table, parts, _, _ = _trust(monkeypatch, np.zeros((96, 2)), z_self_ch1=None)
    row = table.inserted[0]
    assert row['dz_um'] is None and row['dz_rep'] is None
    assert row['dz_max_um'] is None and row['frac_dz_high'] is None


def test_motion_trust_without_triggers_uses_all_bins(monkeypatch):
    table, parts, _, _ = _trust(monkeypatch, np.zeros((96, 2)), triggertimes=())
    row = table.inserted[0]
    assert row['stim_onset'] is None and row['rep_starts'] is None
    trust = np.stack([p['trust'] for p in parts.parts])
    assert row['trust_median'] == pytest.approx(float(np.median(trust)), abs=1e-6)


def test_motion_trust_applies_roi_shifts_in_field_order(monkeypatch):
    """A per-ROI shift that does not match the data moves that ROI's mask off its cell, and only that ROI."""
    n = 96
    det, key, mask = _detection(monkeypatch, np.zeros((n, 2)))
    ids = np.abs(roi_ids_from_mask(mask))
    # MotionRoiMask.get_weights returns ROIs in roi_id order; give them in reverse to check the reordering
    roi_ids = ids[::-1]
    shifts = np.zeros((len(ids), 2))
    shifts[0] = (3., 0.)  # the ROI with the largest id
    det.rows = list(det.inserted)
    parts = _Parts()
    table = _Trust(motion_roi_mask_table=_MaskTable(det, mask, shifts=shifts, roi_ids=roi_ids),
                   stimulus_table=FakeRel(dict(ntrigger_rep=1)), Roi=parts)
    table.make(key)
    by_id = {p['roi_id']: p for p in parts.parts}
    shifted = by_id[int(ids[-1])]
    others = [p for rid, p in by_id.items() if rid != ids[-1]]
    assert np.median(shifted['res_shift']) > 2.
    assert np.median([np.median(p['res_shift']) for p in others]) < 0.5
    assert shifted['trust_median'] < np.median([p['trust_median'] for p in others]) - 0.3
    assert abs(shifted['match_shift_x'] + 3.) < 1.
