import matplotlib

matplotlib.use('Agg')

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

from djimaging.utils.mask_utils import find_disconnected_rois  # noqa: E402
from djimaging.utils.plot_utils import plot_disconnected_rois  # noqa: E402


def _mask():
    mask = np.zeros((10, 8), dtype=int)
    mask[1:3, 1:3] = 1  # ROI 1 in two parts (as after the canvas "Clean mask" bug)
    mask[7:9, 5:8] = 1
    mask[1:3, 5:7] = 2  # connected
    mask[5, 1] = 3  # only diagonally connected
    mask[6, 2] = 3
    return mask


def test_find_disconnected_rois():
    assert find_disconnected_rois(_mask()) == {1: [6, 4]}
    assert find_disconnected_rois(_mask(), connectivity=1) == {1: [6, 4], 3: [1, 1]}
    assert find_disconnected_rois(np.zeros((4, 4), dtype=int)) == {}


@pytest.mark.parametrize('scan_type, ch_average', [('xy', np.arange(80.).reshape(10, 8)), ('xz', None)])
def test_plot_disconnected_rois(scan_type, ch_average):
    fig, axs = plot_disconnected_rois(_mask(), ch_average, scan_type=scan_type, npixartifact=2, title='field')
    labels = [t.get_text() for t in axs[0].texts]
    assert labels == ['1', '1']  # one label per part
    assert 'disconnected ROI(s): [1]' in fig._suptitle.get_text()
    plt.close(fig)
