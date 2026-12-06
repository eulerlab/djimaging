"""TracesTemplate: make, _compute_roi2trace_from_stack (with a synthetic stack instead of a file), key_source,
add_or_update and plotting, without a database. The channel handling of `make` is tested in
test_multichannel_traces.py."""
import warnings
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from djimaging.tables.core import traces
from djimaging.utils.scanm import traces_and_triggers_utils as ttu


class Rel:
    """Rows restricted by dict keys (attributes not in a row are ignored)."""

    def __init__(self, rows, primary_key=(), **attrs):
        self.rows = list(rows)
        self.primary_key = list(primary_key)
        for k, v in attrs.items():
            setattr(self, k, v)

    def __and__(self, key):
        if not isinstance(key, dict):
            return self
        return Rel([r for r in self.rows if all(r[k] == v for k, v in key.items() if k in r)], self.primary_key,
                   **{k: v for k, v in vars(self).items() if k not in ('rows', 'primary_key')})

    def __call__(self):
        return self

    def __len__(self):
        return len(self.rows)

    def fetch1(self, *attrs):
        assert len(self.rows) == 1, self.rows
        values = tuple(self.rows[0][a] for a in attrs)
        return values[0] if len(values) == 1 else values

    def to_arrays(self, attr):
        return np.array([r[attr] for r in self.rows])

    def to_dicts(self):
        return [dict(r) for r in self.rows]


# Scan: 2 line-offset pixels left, 1 retrace pixel right, 8 active x-pixels, 6 lines (y), 2 us per pixel
OFFS_L, OFFS_R, NX, NY, PIX_US = 2, 1, 8, 6, 2.
WPARAMS = dict(user_nxpixlineoffs=OFFS_L, user_npixretrace=OFFS_R, user_dxpix=NX + OFFS_L + OFFS_R,
               user_dypix=NY, user_dzpix=0, realpixdur=PIX_US, user_scantype=11)
NX_TOT = NX + OFFS_L + OFFS_R
FRAME_DT = NX_TOT * NY * PIX_US * 1e-6


def igor_mask(labels: dict, background=1, shape=(NX, NY)):
    """Igor mask (x, y): background `background`, ROI i as -i at the given (x, y) pixels."""
    mask = np.full(shape, background, dtype=int)
    for roi_id, pixels in labels.items():
        for x, y in pixels:
            mask[x, y] = -roi_id
    return mask


# Non-contiguous labels 2, 5, 7; ROI 5 lies in the first x-row (light artifact for npixartifact >= 1)
LABELS = {2: [(3, 1), (4, 1), (3, 2)], 5: [(0, 4), (1, 4)], 7: [(6, 5), (7, 5)]}


def make_stack(n_frames=5, dtype=float, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 100, size=(NX, NY, n_frames)).astype(dtype)


@pytest.fixture
def stack_file(monkeypatch):
    """Replace the file reader: `holder['stack']` is returned as the requested channel."""
    holder = dict(stack=make_stack(), wparams=WPARAMS)

    def load_stacks(filepath, from_raw_data, ch_names):
        assert filepath == 'rec.h5'
        holder['ch_names'] = ch_names
        return {ch_names[0]: holder['stack']}, dict(holder['wparams'])

    monkeypatch.setattr(ttu.read_utils, 'load_stacks', load_stacks)
    return holder


def make_table(roi_mask, as_field_mask='same', npixartifact=0, motion=None):
    presentation = Rel([dict(pres_id=1, npixartifact=npixartifact)])
    roi_mask_table = SimpleNamespace(RoiMaskPresentation=Rel([dict(pres_id=1, roi_mask=roi_mask,
                                                                   as_field_mask=as_field_mask)]))
    return SimpleNamespace(_include_motion_correction=motion is not None, presentation_table=presentation,
                           roi_mask_table=roi_mask_table, motion_roi_mask_table=motion)


def compute(table, roi_ids, precision='line', stack_name='wDataCh0', verboselvl=0):
    return traces.TracesTemplate._compute_roi2trace_from_stack(
        table, dict(pres_id=1), 'rec.h5', np.asarray(roi_ids), precision, False, data_stack_name=stack_name,
        verboselvl=verboselvl)


def expected_trace(stack, pixels):
    return np.mean([stack[x, y].astype(float) for x, y in pixels], axis=0)


# ---------------------------------------------------------------------------------------------------------------------
# _compute_roi2trace_from_stack (no motion)
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('background', [0, 1])
def test_non_contiguous_labels_map_to_their_own_pixels(stack_file, background):
    mask = igor_mask(LABELS, background=background)
    roi2trace, frame_dt = compute(make_table(mask), [2, 5, 7])
    assert sorted(int(k) for k in roi2trace) == [2, 5, 7]
    for roi_id, pixels in LABELS.items():
        np.testing.assert_allclose(roi2trace[roi_id]['trace'], expected_trace(stack_file['stack'], pixels))
        assert roi2trace[roi_id]['trace_valid'] == 1
    assert frame_dt == pytest.approx(FRAME_DT)
    assert stack_file['ch_names'] == ('wDataCh0',)


def test_subset_of_roi_ids_only(stack_file):
    roi2trace, _ = compute(make_table(igor_mask(LABELS)), [7])
    assert list(roi2trace) == [7]
    np.testing.assert_allclose(roi2trace[7]['trace'], expected_trace(stack_file['stack'], LABELS[7]))


def test_requested_channel_is_loaded(stack_file):
    compute(make_table(igor_mask(LABELS)), [2], stack_name='wDataCh1')
    assert stack_file['ch_names'] == ('wDataCh1',)


def test_line_precision_time_offset_is_the_line_start(stack_file):
    """Line precision: all pixels of a line (fixed y) share the time of the line start (incl. line offset pixels);
    the ROI time is the median line of its pixels."""
    roi2trace, frame_dt = compute(make_table(igor_mask(LABELS)), [2, 5, 7], precision='line')
    line_dt = NX_TOT * PIX_US * 1e-6
    frame_times = np.arange(5) * FRAME_DT
    # ROI 2: lines 1, 1, 2 -> median 1; ROI 5: line 4; ROI 7: line 5
    for roi_id, line in [(2, 1), (5, 4), (7, 5)]:
        np.testing.assert_allclose(roi2trace[roi_id]['trace_times'], frame_times + line * line_dt)


def test_pixel_precision_time_offset_includes_x_position(stack_file):
    roi2trace, _ = compute(make_table(igor_mask(LABELS)), [5, 7], precision='pixel')
    frame_times = np.arange(5) * FRAME_DT

    def t_pix(x, y):
        return ((y * NX_TOT) + OFFS_L + x) * PIX_US * 1e-6

    np.testing.assert_allclose(roi2trace[5]['trace_times'], frame_times + np.median([t_pix(0, 4), t_pix(1, 4)]))
    np.testing.assert_allclose(roi2trace[7]['trace_times'], frame_times + np.median([t_pix(6, 5), t_pix(7, 5)]))


def test_mask_is_x_y_like_the_stack(stack_file):
    """The mask is indexed (x, y) like the stack (x, y, t): a transposed mask is refused, not silently used."""
    mask = igor_mask(LABELS)
    with pytest.raises(ValueError, match='must match'):
        compute(make_table(mask.T), [2, 5, 7])


@pytest.mark.parametrize('dtype', [np.int16, np.uint16, np.int32])
def test_int_stacks_do_not_overflow(stack_file, dtype):
    big = np.iinfo(dtype).max - 3
    stack = np.full((NX, NY, 4), big, dtype=dtype)
    stack[..., 1] = big - 1
    stack_file['stack'] = stack
    roi2trace, _ = compute(make_table(igor_mask(LABELS)), [2])
    np.testing.assert_allclose(roi2trace[2]['trace'], [big, big - 1, big, big])
    assert roi2trace[2]['trace'].dtype.kind == 'f'


def test_nan_frame_in_middle_makes_trace_invalid(stack_file):
    stack = make_stack(n_frames=10)
    stack[3, 1, 5] = np.nan  # one pixel of ROI 2, middle frame
    stack_file['stack'] = stack
    with pytest.warns(UserWarning, match='NaN trace'):
        roi2trace, _ = compute(make_table(igor_mask(LABELS)), [2, 7])
    assert roi2trace[2]['trace_valid'] == 0
    assert roi2trace[7]['trace_valid'] == 1


def test_nan_first_frame_is_filled(stack_file):
    stack = make_stack(n_frames=10)
    stack[6, 5, 0] = np.nan  # ROI 7, first frame: filled with the next frame
    stack_file['stack'] = stack
    roi2trace, _ = compute(make_table(igor_mask(LABELS)), [7])
    assert roi2trace[7]['trace_valid'] == 1
    assert roi2trace[7]['trace'][0] == roi2trace[7]['trace'][1]


def test_different_presentation_mask_raises(stack_file):
    with pytest.raises(ValueError, match='inconsistent roi mask'):
        compute(make_table(igor_mask(LABELS), as_field_mask='different'), [2])


def test_missing_roi_raises_for_same_mask(stack_file):
    with pytest.raises(ValueError, match='missing in the mask'):
        compute(make_table(igor_mask(LABELS), as_field_mask='same'), [2, 3])


def test_missing_roi_accepted_for_shifted_mask(stack_file):
    roi2trace, _ = compute(make_table(igor_mask(LABELS), as_field_mask='shifted'), [2, 3])
    assert sorted(int(k) for k in roi2trace) == [2]


@pytest.mark.parametrize('npixartifact, flagged', [(0, []), (1, [5]), (2, [5]), (4, [2, 5])])
def test_light_artifact_flags_rois_in_first_x_lines(stack_file, npixartifact, flagged, capsys):
    roi2trace, _ = compute(make_table(igor_mask(LABELS), npixartifact=npixartifact), [2, 5, 7], verboselvl=1)
    assert sorted(int(k) for k, v in roi2trace.items() if v['incl_artifact']) == flagged
    assert all(isinstance(v['incl_artifact'], (bool, np.bool_)) for v in roi2trace.values())
    if flagged:
        assert 'light artifact' in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------------------------
# _compute_roi2trace_from_stack (motion mode)
# ---------------------------------------------------------------------------------------------------------------------

class FakeMotionRoiMask:
    def __init__(self, field_mask, roi_ids, weights, slow_frames):
        self.field_mask = field_mask
        self.roi_ids = np.asarray(roi_ids)
        self.weights = weights
        estimate = SimpleNamespace(slow_frames=slow_frames)
        self.motion_detection_table = lambda: SimpleNamespace(get_motion=lambda key: estimate)

    def __call__(self):
        return self

    def get_field_mask(self, key):
        return self.field_mask

    def get_weights(self, key):
        return self.roi_ids, self.weights, np.zeros((len(self.roi_ids), 2))


def binary_weights(labels, shape=(NX, NY)):
    ids = sorted(labels)
    weights = np.zeros((len(ids),) + shape, np.float32)
    for i, roi_id in enumerate(ids):
        for x, y in labels[roi_id]:
            weights[i, x, y] = 1.
    return np.array(ids), weights


@pytest.mark.parametrize('precision', ['line', 'pixel'])
def test_motion_mode_with_zero_shifts_matches_static_extraction(stack_file, precision):
    mask = igor_mask(LABELS)
    static, frame_dt_static = compute(make_table(mask), [2, 5, 7], precision=precision)
    ids, weights = binary_weights(LABELS)
    motion = FakeMotionRoiMask(mask, ids, weights, np.zeros((5, 2)))
    moving, frame_dt_motion = compute(make_table(mask, motion=motion), [2, 5, 7], precision=precision)
    assert frame_dt_motion == pytest.approx(frame_dt_static)
    assert sorted(int(k) for k in moving) == sorted(int(k) for k in static)
    for roi_id in static:
        np.testing.assert_allclose(moving[roi_id]['trace'], static[roi_id]['trace'], rtol=1e-5)
        np.testing.assert_allclose(moving[roi_id]['trace_times'], static[roi_id]['trace_times'])
        assert moving[roi_id]['trace_valid'] == static[roi_id]['trace_valid'] == 1


def test_motion_mode_light_artifact_uses_field_mask(stack_file):
    """The presentation weights never contain artifact pixels; the artifact flag comes from the field mask."""
    mask = igor_mask(LABELS)
    ids, weights = binary_weights(LABELS)
    weights[:, :1, :] = 0.  # artifact line dropped from the weights
    motion = FakeMotionRoiMask(mask, ids, weights, np.zeros((5, 2)))
    roi2trace, _ = compute(make_table(mask, npixartifact=1, motion=motion), [2, 5, 7])
    assert {int(k): bool(v['incl_artifact']) for k, v in roi2trace.items()} == {2: False, 5: True, 7: False}


def test_motion_mode_whole_pixel_shift_follows_the_roi(stack_file):
    """A constant displacement of +1 px in x: the registered stack is the raw stack shifted by -1, so weights at the
    reference position read the raw pixels one column further."""
    n_frames = 5
    stack = make_stack(n_frames=n_frames)
    stack_file['stack'] = stack
    labels = {2: [(3, 1), (4, 1)]}
    ids, weights = binary_weights(labels)
    motion = FakeMotionRoiMask(igor_mask(labels), ids, weights, np.tile([1., 0.], (n_frames, 1)))
    roi2trace, _ = compute(make_table(igor_mask(labels), motion=motion), [2])
    np.testing.assert_allclose(roi2trace[2]['trace'], expected_trace(stack, [(4, 1), (5, 1)]), rtol=1e-5)


def test_motion_mode_missing_weights_raise(stack_file):
    ids, weights = binary_weights({2: LABELS[2]})
    motion = FakeMotionRoiMask(igor_mask(LABELS), ids, weights, np.zeros((5, 2)))
    with pytest.raises(ValueError, match='No ROI weights'):
        compute(make_table(igor_mask(LABELS), motion=motion), [2, 7])


# ---------------------------------------------------------------------------------------------------------------------
# make
# ---------------------------------------------------------------------------------------------------------------------

def make_make_table(monkeypatch, roi2trace, frame_dt=0.1, triggertimes=(0.15,), include_artifacts=False,
                    compute_from_stack=True, from_raw_data=False, motion=False, roi_ids=(1, 2, 3), warn=None):
    inserted = []

    @contextmanager
    def local_path(value, store):
        yield 'staged.h5'

    monkeypatch.setattr(traces, 'local_path', local_path)

    def compute_fn(key, filepath, roi_ids_, precision, raw, data_stack_name, verboselvl):
        if warn:
            warnings.warn(warn)
        return roi2trace, frame_dt

    presentation = Rel([dict(pres_id=1, pres_data_file='rec.h5', triggertimes=np.array(triggertimes))],
                       _filepath_store='reference')
    table = SimpleNamespace(
        _use_channels=False, _include_motion_correction=motion,
        raw_params_table=Rel([dict(include_artifacts=include_artifacts, compute_from_stack=compute_from_stack,
                                   trace_precision='line', from_raw_data=from_raw_data)]),
        presentation_table=presentation, roi_table=Rel([dict(roi_id=i) for i in roi_ids]),
        userinfo_table=lambda: SimpleNamespace(get_functional_ch_names=lambda key: ['wDataCh0']),
        _compute_roi2trace_from_stack=compute_fn)

    def insert1(row):
        if row['trace_t0'] is None:
            raise ValueError('bad row')
        inserted.append(row)

    table.insert1 = insert1
    return table, inserted


def roi_entry(n=5, t0=0., valid=1, artifact=None):
    entry = dict(trace=np.arange(float(n)), trace_times=t0 + 0.1 * np.arange(n), trace_valid=valid)
    if artifact is not None:
        entry['incl_artifact'] = artifact
    return entry


def test_make_inserts_one_row_per_roi(monkeypatch):
    roi2trace = {1: roi_entry(t0=0.01), 3: roi_entry(t0=0.03)}
    table, inserted = make_make_table(monkeypatch, roi2trace, frame_dt=0.1)
    traces.TracesTemplate.make(table, dict(pres_id=1))
    assert [r['roi_id'] for r in inserted] == [1, 3]
    assert [r['trace_t0'] for r in inserted] == [0.01, 0.03]
    assert all(r['trace_dt'] == 0.1 and r['trigger_valid'] for r in inserted)
    assert all('ch_id' not in r for r in inserted)


def test_make_trigger_outside_trace_is_invalid(monkeypatch):
    table, inserted = make_make_table(monkeypatch, {1: roi_entry()}, triggertimes=(0.1, 10.))
    traces.TracesTemplate.make(table, dict(pres_id=1))
    assert inserted[0]['trigger_valid'] in (0, False)


@pytest.mark.parametrize('include_artifacts, expected', [(False, [1, 3]), (True, [1, 2, 3])])
def test_make_artifact_rois(monkeypatch, include_artifacts, expected):
    roi2trace = {1: roi_entry(artifact=False), 2: roi_entry(artifact=True), 3: roi_entry()}
    table, inserted = make_make_table(monkeypatch, roi2trace, include_artifacts=include_artifacts)
    traces.TracesTemplate.make(table, dict(pres_id=1))
    assert [r['roi_id'] for r in inserted] == expected


def test_make_unknown_roi_id_raises(monkeypatch):
    table, _ = make_make_table(monkeypatch, {9: roi_entry()})
    with pytest.raises(AssertionError, match='ROI ID 9'):
        traces.TracesTemplate.make(table, dict(pres_id=1))


def test_make_skips_failing_invalid_trace_with_warning(monkeypatch):
    """An invalid ROI without trace (empty arrays, as from accept_missing_rois) is skipped, not inserted."""
    roi2trace = {1: roi_entry(), 2: dict(trace=np.zeros(0), trace_times=np.zeros(0), trace_valid=0)}
    table, inserted = make_make_table(monkeypatch, roi2trace)
    with pytest.warns(UserWarning, match='Skipping invalid trace'):
        traces.TracesTemplate.make(table, dict(pres_id=1))
    assert [r['roi_id'] for r in inserted] == [1]


def test_make_reraises_errors_of_valid_traces(monkeypatch):
    roi2trace = {1: dict(trace=np.zeros(0), trace_times=np.zeros(0), trace_valid=1)}
    table, _ = make_make_table(monkeypatch, roi2trace)
    with pytest.raises(IndexError):
        traces.TracesTemplate.make(table, dict(pres_id=1))


def test_make_nan_warning_gets_presentation_key(monkeypatch):
    table, inserted = make_make_table(monkeypatch, {1: roi_entry(valid=0)}, warn='NaN trace or trace times for ROIs [1]')
    with pytest.warns(UserWarning, match=r"Presentation: \{'pres_id': 1\}, channel wDataCh0"):
        traces.TracesTemplate.make(table, dict(pres_id=1))
    assert inserted[0]['trace_valid'] == 0 and inserted[0]['trigger_valid'] in (0, False)


def test_make_other_warnings_are_passed_on_unchanged(monkeypatch):
    table, _ = make_make_table(monkeypatch, {1: roi_entry()}, warn='something else')
    with pytest.warns(UserWarning, match='^something else$'):
        traces.TracesTemplate.make(table, dict(pres_id=1))


def test_make_loads_igor_traces_without_stack(monkeypatch):
    table, inserted = make_make_table(monkeypatch, {}, compute_from_stack=False)
    calls = []

    def load_roi2trace(filepath, roi_ids):
        calls.append((filepath, list(roi_ids)))
        return {2: roi_entry(t0=0.2)}, 0.1

    monkeypatch.setattr(traces, 'load_roi2trace', load_roi2trace)
    traces.TracesTemplate.make(table, dict(pres_id=1))
    assert calls == [('staged.h5', [1, 2, 3])]
    assert [(r['roi_id'], r['trace_t0']) for r in inserted] == [(2, 0.2)]


@pytest.mark.parametrize('kwargs, match', [(dict(motion=True), 'Motion correction'),
                                           (dict(from_raw_data=True), 'from_raw_data')])
def test_make_requires_compute_from_stack(monkeypatch, kwargs, match):
    table, _ = make_make_table(monkeypatch, {}, compute_from_stack=False, **kwargs)
    with pytest.raises(ValueError, match=match):
        traces.TracesTemplate.make(table, dict(pres_id=1))


def test_make_end_to_end_from_stack(monkeypatch, stack_file):
    """make + _compute_roi2trace_from_stack: ROI ids from the mask labels, t0 from the ROI's line."""
    mask = igor_mask(LABELS)
    table = make_table(mask, npixartifact=1)
    table.presentation_table.rows[0].update(pres_data_file='rec.h5', triggertimes=np.array([FRAME_DT]))
    table.presentation_table._filepath_store = 'reference'
    inserted = []
    table.__dict__.update(
        _use_channels=False, raw_params_table=Rel([dict(include_artifacts=False, compute_from_stack=True,
                                                        trace_precision='line', from_raw_data=False)]),
        roi_table=Rel([dict(roi_id=i) for i in (2, 5, 7)]),
        userinfo_table=lambda: SimpleNamespace(get_functional_ch_names=lambda key: ['wDataCh0']),
        insert1=inserted.append)
    table._compute_roi2trace_from_stack = lambda *a, **kw: traces.TracesTemplate._compute_roi2trace_from_stack(
        table, *a, **kw)

    @contextmanager
    def local_path(value, store):
        yield value

    monkeypatch.setattr(traces, 'local_path', local_path)
    traces.TracesTemplate.make(table, dict(pres_id=1))
    assert [int(r['roi_id']) for r in inserted] == [2, 7]  # 5 is in the light artifact
    line_dt = NX_TOT * PIX_US * 1e-6
    assert [r['trace_t0'] for r in inserted] == pytest.approx([1 * line_dt, 5 * line_dt])
    np.testing.assert_allclose(inserted[1]['trace'], expected_trace(stack_file['stack'], LABELS[7]))


# ---------------------------------------------------------------------------------------------------------------------
# key_source, add_or_update, _get_ch_ids, abstract tables
# ---------------------------------------------------------------------------------------------------------------------

class Expr:
    def __init__(self, name):
        self.name = name

    def proj(self):
        return Expr(f'{self.name}.proj')

    def __and__(self, other):
        return Expr(f'({self.name} & {other.name})')

    def __mul__(self, other):
        return Expr(f'{self.name} * {other.name}')


def test_key_source_without_motion():
    table = SimpleNamespace(presentation_table=Expr('P'), roi_table=Expr('R'), raw_params_table=Expr('Raw'),
                            roi_mask_table=SimpleNamespace(RoiMaskPresentation=Expr('RMP')),
                            _include_motion_correction=False)
    assert traces.TracesTemplate.__dict__['key_source'].fget(table).name == '(P.proj & R.proj) * Raw.proj * RMP.proj'


def test_key_source_with_motion():
    table = SimpleNamespace(presentation_table=Expr('P'), roi_table=Expr('R'), raw_params_table=Expr('Raw'),
                            motion_roi_mask_table=Expr('MRM'), _include_motion_correction=True)
    assert traces.TracesTemplate.__dict__['key_source'].fget(table).name == '(P.proj & R.proj) * Raw.proj * MRM.proj'


def test_key_source_of_unbound_template_is_none():
    table = type('Unbound', (traces.TracesTemplate,), {})()
    assert table.key_source is None
    for name in ['raw_params_table', 'presentation_table', 'roi_mask_table', 'roi_table', 'userinfo_table']:
        assert getattr(table, name) is None
    with pytest.raises(NotImplementedError):
        _ = table.channel_table
    with pytest.raises(NotImplementedError):
        _ = table.motion_roi_mask_table


def test_motion_definition_references_motion_roi_mask():
    table = type('Motion', (traces.TracesTemplate,), {'_include_motion_correction': True})()
    assert '-> self.motion_roi_mask_table' in table.definition


def test_add_or_update_maps_argument_names():
    updated = []
    table = SimpleNamespace(update1=updated.append)
    trace = np.arange(3.)
    traces.TracesTemplate.add_or_update(table, dict(pres_id=1, roi_id=2), trace=trace, trace_t0=0.5, trace_dt=0.1,
                                        valid_trace=1, valid_trigger=0)
    assert updated == [dict(pres_id=1, roi_id=2, trace=trace, trace_t0=0.5, trace_dt=0.1, trace_valid=1,
                            trigger_valid=0)]


def test_get_ch_ids():
    single = SimpleNamespace(_use_channels=False)
    assert traces.TracesTemplate._get_ch_ids(single, {}) == [None]

    class Multi(Rel):
        _use_channels = True

    multi = Multi([dict(roi_id=1, ch_id=1), dict(roi_id=1, ch_id=0), dict(roi_id=2, ch_id=1)])
    assert traces.TracesTemplate._get_ch_ids(multi, dict(roi_id=1)) == [0, 1]
    assert traces.TracesTemplate._get_ch_ids(multi, dict(roi_id=2)) == [1]
    with pytest.raises(ValueError, match='No traces'):
        traces.TracesTemplate._get_ch_ids(multi, dict(roi_id=3))


# ---------------------------------------------------------------------------------------------------------------------
# plotting
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def plt_agg(monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda: None)
    plt.close('all')
    yield plt
    plt.close('all')


class PlotTable(Rel):
    def __init__(self, rows, use_channels):
        pk = ['pres_id', 'roi_id'] + (['ch_id'] if use_channels else [])
        super().__init__(rows, pk, presentation_table=Rel([dict(pres_id=1, triggertimes=np.array([0.2, 0.4]))]))
        self._use_channels = use_channels

    def __and__(self, key):
        restricted = super().__and__(key)
        return PlotTable(restricted.rows, self._use_channels)

    def _get_ch_ids(self, restriction=None):
        return traces.TracesTemplate._get_ch_ids(self, restriction)


def plot_rows(use_channels):
    chs = [0, 1] if use_channels else [None]
    return [dict(pres_id=1, roi_id=r, trace=np.sin(np.arange(10.) + r), trace_t0=0., trace_dt=0.1,
                 **({} if c is None else dict(ch_id=c))) for r in (1, 2, 3) for c in chs]


@pytest.mark.parametrize('use_channels', [False, True])
def test_plot1_one_panel_per_channel(plt_agg, monkeypatch, use_channels):
    table = PlotTable(plot_rows(use_channels), use_channels)
    monkeypatch.setattr(traces, 'get_primary_key', lambda table, key: dict(key))
    traces.TracesTemplate.plot1(table, dict(pres_id=1, roi_id=2, ch_id=0), xlim=(0, 1))
    titles = [ax.get_title() for ax in plt_agg.gcf().axes if ax.get_title().startswith('trace')]
    assert titles == (["trace[ch_id=0]", "trace[ch_id=1]"] if use_channels else ['trace'])


@pytest.mark.parametrize('use_channels', [False, True])
def test_plot_heatmap_per_channel(plt_agg, use_channels):
    table = PlotTable(plot_rows(use_channels), use_channels)
    traces.TracesTemplate.plot(table, dict(pres_id=1))
    titles = [ax.get_title() for ax in plt_agg.gcf().axes if ax.get_title().startswith('traces')]
    assert len(titles) == (2 if use_channels else 1)


def test_plot_warns_if_channels_have_different_rois(plt_agg):
    rows = plot_rows(True)[:-1]  # ROI 3 only in channel 0
    table = PlotTable(rows, True)
    with pytest.warns(UserWarning, match='Not all ROIs'):
        traces.TracesTemplate.plot(table, None, sort=False)
