"""Clean mask in the ROI canvas: cleaning relabels the ROIs; saving afterwards must not merge ROIs."""
import numpy as np
import pytest

from djimaging.utils.mask_utils import load_roi_mask_file


def _roi_pixels(n):
    rois = [np.zeros((8, 6), dtype=bool) for _ in range(n)]
    rois[0][5:7, 3:5] = True  # drawn first, but comes last in the relabelling order
    rois[1][1:3, 0:2] = True
    if n > 2:
        rois[2][1:3, 3:5] = True
    return rois


def make_canvas(tmp_path):
    pytest.importorskip('ipycanvas')
    from djimaging.autorois.roi_canvas import InteractiveRoiCanvas
    rng = np.random.default_rng(0)
    stacks = {'ch0': [rng.random((8, 6, 4)) for _ in range(2)]}
    canvas = InteractiveRoiCanvas(stacks=stacks, output_files=[str(tmp_path / f'mask{i}_ROIs.npy') for i in range(2)])
    canvas.set_read_only(False)
    return canvas


def draw_by_hand(canvas, rois):
    canvas.set_selected_roi(1, update_if_same=True)
    for roi in rois:
        canvas.add_to_current_mask(roi)
        canvas.exec_save_and_new()


@pytest.mark.parametrize('n_rois', [2, 3])
def test_clean_then_save_keeps_rois_separate(tmp_path, n_rois):
    canvas = make_canvas(tmp_path)
    rois = _roi_pixels(n_rois)
    draw_by_hand(canvas, rois)

    canvas.exec_clean()
    assert canvas._selected_roi == 1
    assert np.array_equal(canvas.current_mask, canvas.roi_masks == 1)  # buffer matches the cleaned mask

    canvas.exec_save_all_to_file(raise_error=True)
    for f in canvas.output_files:
        mask = load_roi_mask_file(f)
        assert sorted(np.unique(mask[mask > 0])) == list(range(1, n_rois + 1))
        for roi in rois:  # every drawn ROI is exactly one label
            labels = np.unique(mask[roi])
            assert labels.size == 1 and labels[0] > 0 and np.array_equal(mask == labels[0], roi)
