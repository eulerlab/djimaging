"""CelltypeAssignmentV2Template: key_source, populate, _fetch_data and make on fakes (no database, no saved pickles).

The module-level helpers (classify_cells, baden16_cluster_probs_to_info, extract_features) are tested in
test_classifier_v2_helpers.py.
"""
import datajoint as dj
import matplotlib
import numpy as np
import pytest

from djimaging.tables.classifier_v2 import celltype_assignment_v2 as cta_mod
from djimaging.tables.classifier_v2.celltype_assignment_v2 import CelltypeAssignmentV2Template
from djimaging.utils.baden16_utils import BADEN_CLUSTER_INFO
from tests.tables._fake_dj import FilterRel, make_fake

matplotlib.use('Agg')

FIELD_PK = ['experiment', 'field']
ROI_PK = FIELD_PK + ['roi_id']
TRACE_PK = ROI_PK + ['chirp_stim_name', 'bar_stim_name', 'preprocess_id']


class JoinRel(FilterRel):
    """FilterRel that also applies ``dj.AndList`` of dicts and joins (``*``) with another FilterRel on common
    attributes, keeping the row order of the left operand."""

    def __and__(self, other):
        if isinstance(other, dj.AndList):
            rel = self
            for cond in other:
                rel = rel & cond
            return rel
        return super().__and__(other)

    def __mul__(self, other):
        rows = []
        for r in self.rows:
            for o in other.rows:
                if all(r[k] == o[k] for k in set(r) & set(o)):
                    rows.append({**o, **r})
        pk = list(dict.fromkeys(list(self.primary_key) + list(other.primary_key)))
        return JoinRel(rows=rows, primary_key=pk)


# ---------------------------------------------------------------- fakes

class _SoftClassifier:
    """Soft probabilities peaking at cluster (round(last feature) mod 75) + 1, i.e. set by the ROI size."""

    def __init__(self, classes=None):
        self.classes_ = np.arange(1, 76) if classes is None else np.asarray(classes)
        self.seen = []

    def predict_proba(self, X):
        self.seen.append(np.array(X))
        n = X.shape[0]
        probs = np.full((n, 75), 0.2 / 74)
        probs[np.arange(n), np.round(X[:, -1]).astype(int) % 75] = 0.8
        return probs


def _roi_rows(sizes, field='f1'):
    return [dict(experiment='e', field=field, roi_id=i + 1, roi_size_um2=float(s)) for i, s in enumerate(sizes)]


def _trace_rows(roi_rows, preprocess_id=1, n_chirp=6, n_bar=4):
    rows = []
    for r in roi_rows:
        rid = r['roi_id']
        rows.append(dict(experiment=r['experiment'], field=r['field'], roi_id=rid, chirp_stim_name='chirp',
                         bar_stim_name='movingbar', preprocess_id=preprocess_id,
                         preproc_chirp=np.full(n_chirp, float(rid)), preproc_bar=np.full(n_bar, -float(rid)),
                         ds_pvalue=np.float32(rid / 100.)))
    return rows


def _fetch_table(trace_rows, roi_rows, baden_trace_restriction=None):
    return make_fake(CelltypeAssignmentV2Template, ['make', '_fetch_data'],
                     baden_trace_table=JoinRel(rows=trace_rows, primary_key=TRACE_PK),
                     roi_table=JoinRel(rows=roi_rows, primary_key=ROI_PK),
                     _baden_trace_restriction=baden_trace_restriction)


# ---------------------------------------------------------------- key_source

def test_key_source_is_classifier_times_field():
    table = make_fake(CelltypeAssignmentV2Template, [],
                      classifier_table=JoinRel(rows=[dict(classifier_id=1), dict(classifier_id=2)],
                                               primary_key=['classifier_id']),
                      field_table=JoinRel(rows=[dict(experiment='e', field='f1'), dict(experiment='e', field='f2')],
                                          primary_key=FIELD_PK))
    ks = vars(CelltypeAssignmentV2Template)['key_source'].fget(table)
    assert sorted((r['classifier_id'], r['field']) for r in ks.rows) == [(1, 'f1'), (1, 'f2'), (2, 'f1'), (2, 'f2')]


def test_key_source_none_when_unbound():
    table = make_fake(CelltypeAssignmentV2Template, [])
    assert vars(CelltypeAssignmentV2Template)['key_source'].fget(table) is None


# ---------------------------------------------------------------- populate

def _assignment_cls(classifier_rows):
    class Assignment(CelltypeAssignmentV2Template):
        classifier_table = JoinRel(rows=classifier_rows, primary_key=['classifier_id'])
        baden_trace_table = None
        field_table = None
        roi_table = None

    return Assignment


def _patch_loader(monkeypatch, classifiers):
    """Classifier dicts by file name; check_classifier_dict is skipped (tested elsewhere)."""
    loaded = []

    def load(classifier_file):
        loaded.append(classifier_file)
        return dict(classifier=classifiers[classifier_file], chirp_feats=f'chirp_{classifier_file}',
                    bar_feats=f'bar_{classifier_file}')

    monkeypatch.setattr(cta_mod, 'load_classifier_from_file', load)
    monkeypatch.setattr(cta_mod, 'check_classifier_dict', lambda d: d)
    return loaded


@pytest.fixture
def populate_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(dj.Computed, 'populate',
                        lambda self, *restr, **kw: calls.append((restr, kw)) or dict(success_count=0),
                        raising=False)
    return calls


def test_populate_rejects_parallel_processing(populate_calls):
    with pytest.raises(NotImplementedError):
        _assignment_cls([dict(classifier_id=1, classifier_file='a')])().populate(processes=2)
    assert populate_calls == []


def test_populate_rejects_several_classifiers(monkeypatch, populate_calls):
    _patch_loader(monkeypatch, dict(a=_SoftClassifier(), b=_SoftClassifier()))
    table = _assignment_cls([dict(classifier_id=1, classifier_file='a'), dict(classifier_id=2, classifier_file='b')])()
    with pytest.raises(ValueError, match='Multiple classifiers'):
        table.populate()
    assert populate_calls == []


@pytest.mark.parametrize('reserved', ['classifier', 'chirp_feats', 'bar_feats'])
def test_populate_rejects_reserved_make_kwargs(monkeypatch, populate_calls, reserved):
    _patch_loader(monkeypatch, dict(a=_SoftClassifier()))
    table = _assignment_cls([dict(classifier_id=1, classifier_file='a')])()
    with pytest.raises(ValueError, match=reserved):
        table.populate(make_kwargs={reserved: None})
    assert populate_calls == []


@pytest.mark.parametrize('classes', [np.arange(75, 0, -1), np.arange(0, 75), np.arange(1, 75)])
def test_populate_rejects_unexpected_classes(monkeypatch, populate_calls, classes):
    _patch_loader(monkeypatch, dict(a=_SoftClassifier(classes=classes)))
    table = _assignment_cls([dict(classifier_id=1, classifier_file='a')])()
    with pytest.raises(ValueError):
        table.populate()
    assert populate_calls == []


def test_populate_uses_restricted_classifier_and_forwards_arguments(monkeypatch, populate_calls):
    clf_a, clf_b = _SoftClassifier(), _SoftClassifier()
    loaded = _patch_loader(monkeypatch, dict(a=clf_a, b=clf_b))
    table = _assignment_cls([dict(classifier_id=1, classifier_file='a'), dict(classifier_id=2, classifier_file='b')])()
    user_kwargs = dict(extra=1)
    table.populate(dict(classifier_id=2), dict(field='f1'), make_kwargs=user_kwargs, suppress_errors=True)

    assert loaded == ['b']
    assert user_kwargs == dict(extra=1)  # caller's dict is not modified
    (restr, kw), = populate_calls
    assert restr == (dict(classifier_id=2), dict(field='f1'))
    assert kw['suppress_errors'] is True and kw['processes'] == 1
    assert kw['make_kwargs'] == dict(extra=1, classifier=clf_b, chirp_feats='chirp_b', bar_feats='bar_b')


def test_populate_without_matching_classifier_raises(monkeypatch, populate_calls):
    _patch_loader(monkeypatch, dict(a=_SoftClassifier()))
    table = _assignment_cls([dict(classifier_id=1, classifier_file='a')])()
    with pytest.raises(dj.DataJointError):
        table.populate(dict(classifier_id=3))
    assert populate_calls == []


# ---------------------------------------------------------------- _fetch_data

def test_fetch_data_rows_aligned_with_keys():
    rois = _roi_rows([30, 10, 20])
    traces = _trace_rows(rois)[::-1]  # trace rows in a different order than the ROI rows
    table = _fetch_table(traces, rois)
    roi_keys, chirps, bars, ds_pvalues, sizes = table._fetch_data(dict(classifier_id=1, experiment='e', field='f1'))

    assert chirps.shape == (3, 6) and bars.shape == (3, 4)
    size_by_roi = {r['roi_id']: r['roi_size_um2'] for r in rois}
    for k, chirp, bar, p, s in zip(roi_keys, chirps, bars, ds_pvalues, sizes):
        assert set(k) == set(TRACE_PK)
        assert np.all(chirp == k['roi_id']) and np.all(bar == -k['roi_id'])
        assert p == pytest.approx(k['roi_id'] / 100.)
        assert s == size_by_roi[k['roi_id']]


def test_fetch_data_restricts_to_key_field():
    rois = _roi_rows([10, 20]) + _roi_rows([30], field='f2')
    table = _fetch_table(_trace_rows(rois), rois)
    roi_keys, chirps, *_ = table._fetch_data(dict(classifier_id=1, experiment='e', field='f2'))
    assert [(k['field'], k['roi_id']) for k in roi_keys] == [('f2', 1)]
    assert chirps.shape == (1, 6)


def test_fetch_data_restriction_argument():
    rois = _roi_rows([10, 20, 30])
    table = _fetch_table(_trace_rows(rois), rois)
    roi_keys, chirps, *_ = table._fetch_data(dict(field='f1'), restriction=dict(roi_id=2))
    assert [k['roi_id'] for k in roi_keys] == [2]
    assert np.all(chirps == 2)


def test_fetch_data_several_trace_entries_per_roi():
    rois = _roi_rows([10, 20])
    traces = _trace_rows(rois, preprocess_id=1) + _trace_rows(rois, preprocess_id=2)
    with pytest.raises(ValueError, match='_baden_trace_restriction'):
        _fetch_table(traces, rois)._fetch_data(dict(field='f1'))

    roi_keys, *_ = _fetch_table(traces, rois, dict(preprocess_id=2))._fetch_data(dict(field='f1'))
    assert [(k['roi_id'], k['preprocess_id']) for k in roi_keys] == [(1, 2), (2, 2)]


def test_fetch_data_no_rois():
    rois = _roi_rows([10])
    roi_keys, chirps, bars, ds_pvalues, sizes = _fetch_table(_trace_rows(rois), rois)._fetch_data(dict(field='f9'))
    assert len(roi_keys) == 0 and len(chirps) == 0 and len(sizes) == 0


# ---------------------------------------------------------------- make

def test_make_stores_consistent_predictions_per_roi():
    sizes = [4, 49, 10, 74]  # cluster = size + 1 (49 + 1 = 50 is a dAC cluster)
    rois = _roi_rows(sizes)
    table = _fetch_table(_trace_rows(rois)[::-1], rois)
    clf = _SoftClassifier()
    key = dict(classifier_id=7, experiment='e', field='f1')
    table.make(key, classifier=clf, chirp_feats=np.eye(6)[:, :2], bar_feats=np.eye(4)[:, :1])

    assert len(table.inserted) == 4
    size_by_roi = {r['roi_id']: r['roi_size_um2'] for r in rois}
    group_ids = BADEN_CLUSTER_INFO[:, 2].astype(int)
    supergroups = BADEN_CLUSTER_INFO[:, 3].astype(str)
    for row in table.inserted:
        assert row['classifier_id'] == 7 and row['field'] == 'f1'
        probs = row['probs_per_cluster']
        assert probs.shape == (75,)
        assert row['cluster_id'] == size_by_roi[row['roi_id']] + 1
        assert row['cluster_id'] == np.argmax(probs) + 1
        assert row['prob_cluster'] == pytest.approx(probs.max())
        assert row['group_id'] == group_ids[row['cluster_id'] - 1]
        assert row['supergroup'] == supergroups[row['cluster_id'] - 1]
        assert row['prob_cluster'] <= row['prob_group'] + 1e-12
        assert row['prob_group'] <= row['prob_supergroup'] + 1e-12
        assert row['prob_supergroup'] <= row['prob_class'] + 1e-12
    assert {r['roi_id']: r['supergroup'] for r in table.inserted}[2] == 'dAC'

    # features passed to the classifier: chirp projection, bar projection, ds_pvalue, roi size; in key order
    X, = clf.seen
    assert X.shape == (4, 2 + 1 + 2)
    assert [k['roi_id'] for k in table.inserted] == list(X[:, 0].astype(int))
    np.testing.assert_allclose(X[:, 2], -X[:, 0])
    np.testing.assert_allclose(X[:, 3], X[:, 0] / 100., rtol=1e-6)


def test_make_single_roi():
    rois = _roi_rows([20])
    table = _fetch_table(_trace_rows(rois), rois)
    table.make(dict(classifier_id=1, field='f1'), classifier=_SoftClassifier(),
               chirp_feats=np.eye(6)[:, :2], bar_feats=np.eye(4)[:, :1])
    row, = table.inserted
    assert row['roi_id'] == 1 and row['cluster_id'] == 21


def test_make_no_rois_calls_no_classifier():
    rois = _roi_rows([20])
    table = _fetch_table(_trace_rows(rois), rois)
    clf = _SoftClassifier()
    table.make(dict(classifier_id=1, field='other'), classifier=clf, chirp_feats=None, bar_feats=None)
    assert table.inserted == [] and clf.seen == []


# ---------------------------------------------------------------- plotting (smoke tests)

@pytest.mark.parametrize('kwargs', [dict(), dict(cluster_id=1, group_id=1), dict(cluster_id=1, cluster_name='x')])
def test_plot_group_traces_requires_exactly_one_selector(kwargs):
    table = make_fake(CelltypeAssignmentV2Template, ['plot_group_traces', '_plot_group_traces_key'])
    with pytest.raises(ValueError, match='exactly one'):
        table.plot_group_traces(**kwargs)
    with pytest.raises(ValueError, match='exactly one'):
        table._plot_group_traces_key(dict(classifier_id=1), 0., **kwargs)


def test_plot_type_distribution_invalid_level():
    table = make_fake(CelltypeAssignmentV2Template, ['plot_type_distribution'])
    with pytest.raises(ValueError, match='level'):
        table.plot_type_distribution(min_prob=0., level='type')


@pytest.mark.parametrize('is_baden_data', [False, True])
def test_plot_group_traces_row(is_baden_data):
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 4)
    CelltypeAssignmentV2Template._plot_group_traces_row(
        axs, rng.normal(size=(30, 8)), rng.normal(size=(30, 5)), rng.uniform(size=30), rng.uniform(50, 700, 30),
        is_baden_data=is_baden_data, n_traces_max=5)
    assert len(axs[0].lines) == 6 and len(axs[1].lines) == 6  # 5 sampled traces + mean
    plt.close(fig)


@pytest.mark.parametrize('level', ['cluster', 'group', 'super'])
def test_plot_type_distribution_without_baden_data(level):
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.DataFrame(dict(classifier_id=[1, 1, 1], cluster_id=[1, 2, 50], group_id=[1, 1, 40],
                           supergroup=['OFF', 'OFF', 'dAC'], prob_cluster=[0.9, 0.1, 0.8],
                           prob_group=[0.9, 0.5, 0.8], prob_supergroup=[0.9, 0.6, 0.8]))
    table = make_fake(CelltypeAssignmentV2Template, ['_plot_type_distribution'])
    table._plot_type_distribution(df=df, min_prob=0.5, level=level, plot_baden_data=False)
    ax = plt.gcf().axes[0]
    assert sum(p.get_height() for p in ax.patches) == (2 if level == 'cluster' else 3)
    plt.close('all')


def _baden_data(n=40, n_chirp=6, n_bar=4, seed=0):
    rng = np.random.default_rng(seed)
    cis = np.tile([1, 2, 50, 51], n // 4)
    gis = BADEN_CLUSTER_INFO[cis - 1, 2].astype(int)
    sgs = BADEN_CLUSTER_INFO[cis - 1, 3].astype(str)
    chirps, bars = rng.normal(size=(n, n_chirp)), rng.normal(size=(n, n_bar))
    return (cis, gis, sgs, chirps, rng.uniform(size=n), bars, rng.uniform(size=n), rng.uniform(size=n),
            rng.uniform(size=n), rng.uniform(50, 300, n))


@pytest.fixture
def plot_table(monkeypatch):
    """Table whose _fetch_data returns all ROIs (string and relation restrictions are ignored by the fakes)."""
    monkeypatch.setattr(cta_mod, 'load_baden_data', lambda *a, **kw: _baden_data())
    monkeypatch.setattr(cta_mod, 'file_store_path', lambda path, store: path)

    def make(rois):
        table = _fetch_table(_trace_rows(rois), rois)
        type(table).__and__ = lambda self, other: self
        table._baden_data_file, table._reference_store = 'baden.mat', 'reference'
        for name in ['plot_group_traces', '_plot_group_traces_key', '_plot_group_traces_row',
                     'plot_type_distribution', '_plot_type_distribution']:
            setattr(type(table), name, vars(CelltypeAssignmentV2Template)[name])
        return table

    yield make
    import matplotlib.pyplot as plt
    plt.close('all')


@pytest.mark.parametrize('selector', [dict(cluster_id=1), dict(group_id=1), dict(cluster_name='1')])
@pytest.mark.parametrize('plot_baden_data', [False, True])
def test_plot_group_traces_key(plot_table, selector, plot_baden_data):
    import matplotlib.pyplot as plt
    table = plot_table(_roi_rows([10, 20, 30]))
    table._plot_group_traces_key(dict(classifier_id=1), min_prob=0.5, plot_baden_data=plot_baden_data,
                                 xlim_chirp=(0, 5), **selector)
    axs = plt.gcf().axes
    n_baden = np.sum(_baden_data()[1] == 1) if 'group_id' in selector else np.sum(_baden_data()[0] == 1)
    assert len(axs[0].lines) == 3 + 1 + ((min(n_baden, 20) + 1) if plot_baden_data else 0)
    if plot_baden_data:
        assert axs[0].get_title().startswith('cc(mu_a, mu_b)=')


@pytest.mark.xfail(strict=True, reason="BUG: crashes (corrcoef / max of empty arrays) when no cell matches")
def test_plot_group_traces_key_no_matching_cells(plot_table):
    import matplotlib.pyplot as plt
    table = plot_table(_roi_rows([10]))
    table._fetch_data = lambda key, restriction=None: ([], np.array([]), np.array([]), np.array([]), np.array([]))
    for plot_baden_data in [False, True]:
        with pytest.warns(UserWarning, match='No cells'):
            table._plot_group_traces_key(dict(classifier_id=1), min_prob=0.5, cluster_id=1,
                                         plot_baden_data=plot_baden_data)
    assert plt.get_fignums() == []


def test_plot_group_traces_per_classifier(plot_table):
    import pandas as pd
    table = plot_table(_roi_rows([10, 20]))
    calls = []
    table._plot_group_traces_key = lambda **kw: calls.append(kw)
    table.to_pandas = lambda: pd.DataFrame(dict(classifier_id=[1, 1, 2], roi_id=[1, 2, 1], cluster_id=[3, 3, 3])
                                           ).set_index(['classifier_id', 'roi_id'])
    table.plot_group_traces(group_id=2, min_prob=0.3)
    assert [c['classifier_key'] for c in calls] == [dict(classifier_id=1), dict(classifier_id=2)]
    assert all(c['group_id'] == 2 and c['min_prob'] == 0.3 for c in calls)

    table.to_pandas = lambda: pd.DataFrame(columns=['classifier_id', 'roi_id']).set_index(['classifier_id', 'roi_id'])
    with pytest.raises(ValueError, match='No cell type'):
        table.plot_group_traces(group_id=2)


@pytest.mark.parametrize('level', ['cluster', 'group', 'super'])
def test_plot_type_distribution_with_baden_data(plot_table, monkeypatch, level):
    import matplotlib.pyplot as plt
    import pandas as pd
    monkeypatch.setattr(plt, 'show', lambda: None)
    table = plot_table(_roi_rows([10]))
    table.to_pandas = lambda: pd.DataFrame(dict(
        classifier_id=[1, 1, 2], roi_id=[1, 2, 1], cluster_id=[1, 50, 2], group_id=[1, 40, 1],
        supergroup=['OFF', 'dAC', 'OFF'], prob_cluster=[0.9, 0.9, 0.9], prob_group=[0.9, 0.9, 0.9],
        prob_supergroup=[0.9, 0.9, 0.9])).set_index(['classifier_id', 'roi_id'])
    table.plot_type_distribution(min_prob=0.5, level=level)
    assert len(plt.get_fignums()) == 2  # one figure per classifier
