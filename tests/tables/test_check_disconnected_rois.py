import numpy as np

from djimaging.tables.core.roi_mask import RoiMaskTemplate
from djimaging.utils.mask_format_utils import to_igor_format


class _Rows:
    def __init__(self, rows, primary_key):
        self._rows, self._primary_key = rows, primary_key

    def proj(self):
        return self

    def to_dicts(self):
        return [{k: r[k] for k in self._primary_key} for r in self._rows]

    def fetch1(self, *attrs):
        assert len(self._rows) == 1
        values = tuple(self._rows[0][a] for a in attrs)
        return values[0] if len(values) == 1 else values


class _MaskTable:
    primary_key = ['field', 'pres']

    def __init__(self, rows):
        self.rows = rows

    def __and__(self, key):
        return _Rows([r for r in self.rows if all(r[k] == v for k, v in key.items())], self.primary_key)


def _masks():
    ok = np.zeros((8, 8), dtype=int)
    ok[1:3, 1:3] = 1
    ok[5:7, 5:7] = 2
    merged = ok.copy()
    merged[5:7, 1:3] = 1  # ROI 1: two cells
    return ok, merged


class _FakeRoiMask:
    check_disconnected_rois = RoiMaskTemplate.check_disconnected_rois
    _stored_mask_table = RoiMaskTemplate._stored_mask_table

    def __init__(self, presentation_masks=True):
        ok, merged = _masks()
        rows = [dict(field=1, pres=0, roi_mask=to_igor_format(ok), roi_mask_file='ROIs/p0_ROIs.npy'),
                dict(field=1, pres=1, roi_mask=to_igor_format(merged), roi_mask_file='ROIs/p1_ROIs.npy'),
                dict(field=2, pres=0, roi_mask=to_igor_format(merged), roi_mask_file='ROIs/f2_ROIs.npy')]
        self._presentation_masks = presentation_masks
        self.RoiMaskPresentation = _MaskTable(rows)
        self.field_rows = _MaskTable([rows[0]])
        self.plotted = []

    def __and__(self, key):  # motion mode: field masks
        return self.field_rows & key

    def plot_disconnected_rois(self, key, connectivity=2, gamma=0.5):
        self.plotted.append(key)


def test_check_disconnected_rois(capsys):
    table = _FakeRoiMask()
    problems = table.check_disconnected_rois(plot=True)
    assert [p['key'] for p in problems] == [dict(field=1, pres=1), dict(field=2, pres=0)]
    assert problems[0]['roi_ids'] == [1] and problems[0]['part_sizes'] == {1: [4, 4]}
    assert problems[0]['roi_mask_file'] == 'ROIs/p1_ROIs.npy'
    assert table.plotted == [p['key'] for p in problems]
    assert '2 of 3 mask(s)' in capsys.readouterr().out

    assert [p['key'] for p in table.check_disconnected_rois(dict(field=2), verbose=False)] == [dict(field=2, pres=0)]


def test_check_disconnected_rois_motion_mode():
    table = _FakeRoiMask(presentation_masks=False)  # checks the field masks
    assert table.check_disconnected_rois(verbose=False) == []
