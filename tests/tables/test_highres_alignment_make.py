"""HighResAlignmentTemplate.make on synthetic fields with a known HR shift and scale (fake relations, no database)."""
import numpy as np
import pytest
from scipy import ndimage

from djimaging.tables.misc import highres_alignment as hra
from djimaging.tables.misc.highres_alignment import HighResAlignmentTemplate, _none_if_nan
from djimaging.utils.highres_alignment import resample_to_field
from tests.tables._fake_dj import FakeRel, KeyedRel, make_fake

N = 48  # field px
FIELD_PX = 1.5  # um
PAD = 6  # field px of extra canvas so that shifted HR scans stay inside
PRES_PK = ['experimenter', 'date', 'exp_num', 'field', 'stim_name', 'condition']
KEY = dict(experimenter='X', date='2020-01-01', exp_num=1, field='GCL1', hr_field='HR1')
PRES_ABS = (100., -20., 5.)
HR_ABS = (101.5, -22., 7.25)


def _scene(scale, seed=0):
    """Functional (cells) and structural (vessels) channel on a fine grid of FIELD_PX / scale um, padded."""
    rng = np.random.default_rng(seed)
    n = (N + 2 * PAD) * scale
    x = np.arange(n) / scale  # [field px]
    cells = np.zeros((n, n))
    for cx, cy in rng.uniform(PAD + 2, N + PAD - 2, (35, 2)):
        cells += np.exp(-((x[:, None] - cx) ** 2 + (x[None, :] - cy) ** 2) / (2 * 1.7 ** 2))
    vessels = np.zeros((n, n))
    for _ in range(4):
        a, b = rng.uniform(PAD, N + PAD, 2)
        ang = rng.uniform(0, np.pi)
        d = np.abs((x[:, None] - a) * np.sin(ang) - (x[None, :] - b) * np.cos(ang))
        vessels += np.exp(-d ** 2 / (2 * 1.0 ** 2))
    return 100 + 50 * cells, 100 + 50 * vessels


def _cells_mask(img, q=0.7):
    lab, n = ndimage.label(img > np.percentile(img, 100 * q))
    mask = np.ones(img.shape, int)
    for i in range(1, n + 1):
        mask[lab == i] = -i
    return mask


def _data(shift, scale=4):
    """Field mean images (N x N) and HR images (N*scale x N*scale) whose content is displaced by ``shift`` [field px]:
    the content at field position p is at p + shift in the HR."""
    c, v = _scene(scale)
    sl = slice(PAD * scale, (PAD + N) * scale)
    hr_px = FIELD_PX / scale
    field = [resample_to_field(img[sl, sl], hr_px, (N, N), FIELD_PX) for img in (c, v)]
    hr = [ndimage.shift(img, np.asarray(shift) * scale, order=1)[sl, sl] for img in (c, v)]
    return field, hr


def _ch_rel(averages):
    """StackAverages part table: restricting by ch_name selects that channel's rows (empty if missing)."""
    rels = {ch: FakeRel(rows=[] if avg is None else [dict(ch_name=ch, ch_average=avg)])
            for ch, avg in averages.items()}
    return KeyedRel('ch_name', rels)


class _UserInfo(FakeRel):
    def __init__(self, functional, all_chs):
        super().__init__(dict(data_stack_name=functional[0]))
        self._functional, self._all = functional, all_chs

    def get_functional_ch_names(self, key=None):
        return list(self._functional)

    def get_ch_names(self, key=None):
        return list(self._all)


def _table(field, hr, scale, roi_mask, *, hr_avgs=None, pres_avgs=None, chs=('wDataCh0', 'wDataCh1'),
           scan_type='xy', npix_hr=0, npix_field=0):
    hr_avgs = dict(wDataCh0=hr[0], wDataCh1=hr[1]) if hr_avgs is None else hr_avgs
    pres_avgs = dict(wDataCh0=field[0], wDataCh1=field[1]) if pres_avgs is None else pres_avgs
    pres_key = dict(experimenter='X', date='2020-01-01', exp_num=1, field='GCL1', stim_name='noise', condition='c')
    roi_row = dict(pres_key, roi_mask=roi_mask, extra_attr='ignored')
    presentation = FakeRel(dict(pres_key, pixel_size_um=np.float32(FIELD_PX), npixartifact=npix_field,
                                absx=PRES_ABS[0], absy=PRES_ABS[1], absz=PRES_ABS[2]),
                           primary_key=PRES_PK, StackAverages=_ch_rel(pres_avgs))
    highres = FakeRel(dict(KEY, pixel_size_um=np.float32(FIELD_PX / scale), npixartifact=npix_hr,
                           absx=HR_ABS[0], absy=HR_ABS[1], absz=HR_ABS[2], scan_type=scan_type),
                      StackAverages=_ch_rel(hr_avgs))
    return make_fake(HighResAlignmentTemplate, ['make', '_channel_names', '_mask_presentation_key'],
                     _max_shift=HighResAlignmentTemplate._max_shift,
                     roi_mask_table=FakeRel(roi_row), presentation_table=presentation, highres_table=highres,
                     userinfo_table=_UserInfo([chs[0]], list(chs)))


@pytest.fixture(scope='module')
def data4():
    shift = (1.3, -0.8)
    field, hr = _data(shift, scale=4)
    return shift, field, hr, _cells_mask(field[0])


def test_make_recovers_shift_and_stores_entry(data4):
    shift, field, hr, mask = data4
    table = _table(field, hr, 4, mask)
    key = dict(KEY)
    table.make(key)
    assert key == KEY

    entry, = table.inserted
    assert {k: entry[k] for k in KEY} == KEY
    # sign convention: content at mask position p is at p + shift in the HR
    assert entry['shift_x'] == pytest.approx(shift[0], abs=0.15)
    assert entry['shift_y'] == pytest.approx(shift[1], abs=0.15)
    assert entry['shift_x_um'] == pytest.approx(entry['shift_x'] * FIELD_PX, rel=1e-5)
    assert entry['shift_y_um'] == pytest.approx(entry['shift_y'] * FIELD_PX, rel=1e-5)
    assert entry['scale'] == pytest.approx(4., rel=1e-5)
    assert entry['match_ch0'] > 0.9 and entry['match_ch1'] > 0.9
    assert entry['dz_um_approx'] is not None and entry['dz_um_approx'] < 2
    assert entry['mask_fit_hr'] is not None and entry['mask_fit_ref'] is not None
    assert entry['mask_fit_hr'] > 0.5 * entry['mask_fit_ref']
    # HR minus mask presentation stage position
    assert entry['stage_dx_um'] == pytest.approx(HR_ABS[0] - PRES_ABS[0])
    assert entry['stage_dy_um'] == pytest.approx(HR_ABS[1] - PRES_ABS[1])
    assert entry['stage_dz_um'] == pytest.approx(HR_ABS[2] - PRES_ABS[2])
    for k in ('shift_x', 'shift_y', 'shift_x_um', 'shift_y_um', 'peak', 'match_ch0', 'match_ch1', 'dz_um_approx',
              'mask_fit_hr', 'mask_fit_ref', 'scale', 'stage_dx_um', 'stage_dy_um', 'stage_dz_um'):
        assert type(entry[k]) is float, k
    # stored HR images are on the field grid, in the frame of the ROI mask (i.e. aligned to the mask presentation)
    for ch, ref in (('hr_ch0', field[0]), ('hr_ch1', field[1])):
        img = entry[ch]
        assert img.dtype == np.float32 and img.shape == (N, N)
        inner = (slice(5, -5), slice(5, -5))
        assert np.all(np.isfinite(img[inner]))
        assert np.corrcoef(img[inner].ravel(), ref[inner].ravel())[0, 1] > 0.95


def test_make_other_scale_and_artifact_lines():
    """Non-power-of-two scale and light artifact lines in both recordings."""
    shift = (-1.6, 0.7)
    field, hr = _data(shift, scale=3)
    table = _table(field, hr, 3, _cells_mask(field[0]), npix_hr=6, npix_field=2)
    table.make(dict(KEY))
    entry, = table.inserted
    assert entry['scale'] == pytest.approx(3., rel=1e-5)
    assert entry['shift_x'] == pytest.approx(shift[0], abs=0.15)
    assert entry['shift_y'] == pytest.approx(shift[1], abs=0.15)


def test_make_without_structural_channel(data4):
    shift, field, hr, mask = data4
    table = _table(field, hr, 4, mask, chs=('wDataCh0',))
    table.make(dict(KEY))
    entry, = table.inserted
    assert entry['shift_x'] == pytest.approx(shift[0], abs=0.15)
    assert entry['shift_y'] == pytest.approx(shift[1], abs=0.15)
    assert entry['match_ch1'] is None and entry['hr_ch1'] is None
    assert entry['match_ch0'] > 0.9
    assert entry['dz_um_approx'] is not None  # from ch0


@pytest.mark.parametrize('missing', ['hr', 'pres'])
def test_make_structural_average_missing_falls_back_to_functional(data4, missing):
    shift, field, hr, mask = data4
    avgs = dict(wDataCh0=(hr if missing == 'hr' else field)[0], wDataCh1=None)
    kw = dict(hr_avgs=avgs) if missing == 'hr' else dict(pres_avgs=avgs)
    table = _table(field, hr, 4, mask, **kw)
    table.make(dict(KEY))
    entry, = table.inserted
    assert entry['match_ch1'] is None and entry['hr_ch1'] is None
    assert entry['shift_x'] == pytest.approx(shift[0], abs=0.15)


@pytest.mark.parametrize('missing', ['hr', 'pres'])
def test_make_functional_average_missing_raises(data4, missing):
    shift, field, hr, mask = data4
    avgs = dict(wDataCh0=None, wDataCh1=(hr if missing == 'hr' else field)[1])
    kw = dict(hr_avgs=avgs) if missing == 'hr' else dict(pres_avgs=avgs)
    table = _table(field, hr, 4, mask, **kw)
    with pytest.raises(ValueError, match='Missing channel average'):
        table.make(dict(KEY))
    assert table.inserted == []


@pytest.mark.parametrize('scan_type', ['xz', 'xyz'])
def test_make_rejects_non_xy_highres(data4, scan_type):
    shift, field, hr, mask = data4
    table = _table(field, hr, 4, mask, scan_type=scan_type)
    with pytest.raises(ValueError, match='only xy scans'):
        table.make(dict(KEY))
    assert table.inserted == []


def test_make_nan_results_are_stored_as_null(data4, monkeypatch):
    """NaN outputs of the alignment (e.g. no valid pixels) become NULL, not NaN, in the nullable attributes."""
    shift, field, hr, mask = data4
    import djimaging.utils.highres_alignment as util

    def fake_align(*args, **kwargs):
        return dict(shift=np.array([0.5, -0.5]), shift_um=np.array([0.75, -0.75]), peak=np.float64(0.3),
                    match_ch0=np.nan, match_ch1=np.nan, dz_um_approx=np.nan, scale=np.float64(4.),
                    hr_ch0=np.zeros((N, N)), hr_ch1=None)  # no mask_fit keys

    monkeypatch.setattr(util, 'align_highres', fake_align)
    table = _table(field, hr, 4, mask)
    table.make(dict(KEY))
    entry, = table.inserted
    for k in ('match_ch0', 'match_ch1', 'dz_um_approx', 'mask_fit_hr', 'mask_fit_ref'):
        assert entry[k] is None, k
    assert entry['hr_ch1'] is None and entry['hr_ch0'].dtype == np.float32


def test_make_passes_pixel_sizes_and_artifacts_to_alignment(data4, monkeypatch):
    shift, field, hr, mask = data4
    import djimaging.utils.highres_alignment as util
    calls = []

    def fake_align(hr0, hr1, hr_px, hr_npix, ref0, ref1, f_px, f_npix, roi_mask=None, max_shift=None):
        calls.append(dict(hr0=hr0, hr1=hr1, hr_px=hr_px, hr_npix=hr_npix, ref0=ref0, ref1=ref1, f_px=f_px,
                          f_npix=f_npix, roi_mask=roi_mask, max_shift=max_shift))
        return dict(shift=np.zeros(2), shift_um=np.zeros(2), peak=1., match_ch0=1., match_ch1=1., dz_um_approx=0.,
                    scale=f_px / hr_px, hr_ch0=np.zeros((N, N)), hr_ch1=np.zeros((N, N)))

    monkeypatch.setattr(util, 'align_highres', fake_align)
    table = _table(field, hr, 4, mask, npix_hr=7, npix_field=3)
    table.make(dict(KEY))
    c, = calls
    assert c['hr_px'] == pytest.approx(FIELD_PX / 4) and c['f_px'] == pytest.approx(FIELD_PX)
    assert (c['hr_npix'], c['f_npix']) == (7, 3)
    assert type(c['hr_npix']) is int and type(c['f_npix']) is int
    assert c['hr0'] is not None and np.array_equal(c['hr0'], hr[0]) and np.array_equal(c['hr1'], hr[1])
    assert np.array_equal(c['ref0'], field[0]) and np.array_equal(c['ref1'], field[1])
    assert np.array_equal(c['roi_mask'], mask)
    assert c['max_shift'] == HighResAlignmentTemplate._max_shift


def test_mask_presentation_key_keeps_only_presentation_primary_key(data4):
    shift, field, hr, mask = data4
    table = _table(field, hr, 4, mask)
    pres_key = table._mask_presentation_key(dict(KEY))
    assert list(pres_key) == PRES_PK
    assert pres_key['stim_name'] == 'noise' and pres_key['condition'] == 'c'


def test_channel_names():
    table = make_fake(HighResAlignmentTemplate, ['_channel_names'],
                      userinfo_table=_UserInfo(['wDataCh0'], ['wDataCh0', 'wDataCh1']))
    assert table._channel_names(KEY) == ('wDataCh0', 'wDataCh1')
    table.userinfo_table = _UserInfo(['wDataCh1'], ['wDataCh0', 'wDataCh1'])
    assert table._channel_names(KEY) == ('wDataCh1', 'wDataCh0')
    table.userinfo_table = _UserInfo(['wDataCh0'], ['wDataCh0'])
    assert table._channel_names(KEY) == ('wDataCh0', None)


def test_key_source():
    class Rel:
        def __init__(self, name):
            self.name = name

        def proj(self):
            return self

        def __mul__(self, other):
            return ('join', self.name, other.name)

    key_source = vars(HighResAlignmentTemplate)['key_source'].fget
    table = make_fake(HighResAlignmentTemplate, [], highres_table=Rel('hr'), roi_mask_table=Rel('mask'))
    assert key_source(table) == ('join', 'hr', 'mask')
    assert key_source(make_fake(HighResAlignmentTemplate, [], highres_table=None, roi_mask_table=None)) is None


def test_definition_references_upstream_tables():
    definition = vars(HighResAlignmentTemplate)['definition'].fget(None)
    assert '-> self.highres_table' in definition and '-> self.roi_mask_table' in definition


@pytest.mark.parametrize('x, expected', [
    (1.5, 1.5), (np.float32(2.), 2.), (np.array(4.), 4.), (0, 0.)])
def test_none_if_nan_finite(x, expected):
    out = _none_if_nan(x)
    assert type(out) is float and out == expected


@pytest.mark.parametrize('x', [np.nan, np.inf, -np.inf, np.float32('nan')])
def test_none_if_nan_nonfinite(x):
    assert hra._none_if_nan(x) is None
