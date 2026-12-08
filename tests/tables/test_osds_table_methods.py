"""OsDsIndexesTemplate definition, key_source, make (NaN baseline, dtypes), plot1 and plot on fakes (no database)."""
from unittest import mock

import matplotlib
import numpy as np
import pytest
from matplotlib import pyplot as plt

from djimaging.tables.response.movingbar.orientation import OsDsIndexesTemplate
from tests.tables._fake_dj import FakeRel, make_fake

matplotlib.use('Agg')

DIRECTIONS_DEG = np.array([0, 180, 45, 225, 90, 270, 135, 315])
DT = 0.128
KEY = dict(roi_id=1)


def _snippets(pref_deg, n_reps=3):
    times = np.arange(32) * DT
    kernel = np.exp(-((times - 1.7) / 0.45) ** 2)
    gains = 1 + 0.8 * np.cos(np.deg2rad(DIRECTIONS_DEG) - np.deg2rad(pref_deg))
    return np.stack([kernel * g * r for r in np.linspace(0.95, 1.05, n_reps) for g in gains], axis=1)


def _stimulus(snippet_base_dt=5 * 0.128):
    return FakeRel(dict(trial_info=[dict(name=d) for d in DIRECTIONS_DEG], snippet_base_dt=snippet_base_dt))


def _make_entry(snippets, reduced_storage, snippet_base_dt=5 * 0.128):
    table = make_fake(OsDsIndexesTemplate, ['make'], _reduced_storage=reduced_storage, _n_shuffles=20, _seed=0,
                      stimulus_table=_stimulus(snippet_base_dt),
                      snippets_table=FakeRel(dict(snippets_dt=DT, snippets=snippets)))
    table.make(dict(KEY))
    return table.inserted[0]


# ---------------------------------------------------------------- definition

@pytest.mark.parametrize('reduced', [True, False])
def test_definition_null_distributions_only_without_reduced_storage(reduced):
    table = make_fake(OsDsIndexesTemplate, [], _reduced_storage=reduced)
    definition = vars(OsDsIndexesTemplate)['definition'].fget(table)
    assert '-> self.snippets_table' in definition
    for attr in ['ds_null', 'os_null', 'avg_sorted_resp']:
        assert (attr in definition) is (not reduced)


def test_definition_matches_make_entry():
    """Every attribute make inserts must be declared (and vice versa), for both storage modes."""
    snippets = _snippets(90.)
    for reduced in [True, False]:
        table = make_fake(OsDsIndexesTemplate, [], _reduced_storage=reduced)
        definition = vars(OsDsIndexesTemplate)['definition'].fget(table)
        declared = {line.split(':')[0].strip() for line in definition.split('\n')
                    if ':' in line and not line.strip().startswith('#')}
        entry = _make_entry(snippets, reduced_storage=reduced)
        assert set(entry) - set(KEY) == declared


# ---------------------------------------------------------------- key_source

def test_key_source_none_when_unbound():
    table = make_fake(OsDsIndexesTemplate, [])
    assert vars(OsDsIndexesTemplate)['key_source'].fget(table) is None


def test_key_source_restricts_snippets_by_movingbar_stimulus():
    restrictions = []

    class _Rel(FakeRel):
        def __and__(self, other):
            restrictions.append(other)
            return self

    snippets, stimulus = _Rel(dict(roi_id=1)), _Rel(dict(stim_name='movingbar'))
    table = make_fake(OsDsIndexesTemplate, [], snippets_table=snippets, stimulus_table=stimulus)
    ks = vars(OsDsIndexesTemplate)['key_source'].fget(table)
    assert ks is snippets
    assert "stim_name = 'movingbar'" in restrictions[0]
    assert "stim_family = 'movingbar'" in restrictions[0]
    assert restrictions[1] is stimulus


# ---------------------------------------------------------------- make

def test_make_warns_for_nan_trial_baseline():
    with pytest.warns(UserWarning, match='snippet_base_dt'):
        _make_entry(_snippets(0.), reduced_storage=True, snippet_base_dt=np.nan)


def test_make_stores_float32_arrays_and_scalar_indexes():
    entry = _make_entry(_snippets(135.), reduced_storage=False)
    for attr in ['time_component', 'dir_component', 'surrogate_v', 'ds_null', 'os_null', 'avg_sorted_resp']:
        assert entry[attr].dtype == np.float32
    assert entry['time_component'].shape == (32,)
    assert entry['dir_component'].shape == (8,)
    assert entry['time_component_dt'] == DT
    for attr in ['ds_index', 'ds_pvalue', 'pref_dir', 'os_index', 'os_pvalue', 'pref_or', 'on_off', 'd_qi']:
        assert np.ndim(entry[attr]) == 0 and np.isfinite(entry[attr])
    assert 0 <= entry['ds_pvalue'] <= 1 and 0 <= entry['os_pvalue'] <= 1


# ---------------------------------------------------------------- plot1 / plot

def _plot_table(entry, snippets, reduced_storage):
    namespace = {name: vars(OsDsIndexesTemplate)[name] for name in ['plot1', 'plot']}
    plot_cls = type('PlotRel', (FakeRel,), namespace)
    return plot_cls(entry, primary_key=list(KEY), _reduced_storage=reduced_storage,
                    stimulus_table=_stimulus(), snippets_table=FakeRel(dict(snippets_dt=DT, snippets=snippets)))


@pytest.mark.parametrize('reduced', [True, False])
@pytest.mark.parametrize('pref_deg, ax_idx', [(0., 5), (45., 2), (90., 1), (135., 0), (180., 3), (270., 7)])
def test_plot1_direction_panels_around_polar_plot(reduced, pref_deg, ax_idx):
    """The trace of each direction is drawn in the panel at that direction around the polar plot (0 deg = right)."""
    snippets = _snippets(pref_deg)
    entry = _make_entry(snippets, reduced_storage=reduced)
    table = _plot_table(entry, snippets, reduced)
    table.plot1(dict(KEY, extra='ignored'))
    fig = plt.gcf()
    try:
        panels = [ax for ax in fig.axes if ax.name != 'polar']
        polar = [ax for ax in fig.axes if ax.name == 'polar']
        assert len(panels) == 8 and len(polar) == 1
        # panels keep their grid order (top-left .. bottom-right without the centre)
        grid_idx = [0, 1, 2, 3, 5, 6, 7, 8]
        areas = {}
        for gi, ax in zip(grid_idx, panels):
            verts = ax.collections[0].get_paths()[0].vertices
            areas[gi] = np.max(verts[:, 1])
        assert max(areas, key=areas.get) == ax_idx
        # red line points into the preferred direction
        red = [ln for ln in polar[0].get_lines() if ln.get_color() == 'r'][0]
        assert np.mod(red.get_xdata()[1], 2 * np.pi) == pytest.approx(np.deg2rad(pref_deg) % (2 * np.pi), abs=1e-5)
        assert f"Pref-Dir: {pref_deg:.0f}" in fig._suptitle.get_text()
    finally:
        plt.close('all')


def test_plot_histograms_of_all_indexes():
    noise = np.random.default_rng(0).normal(0, 0.3, (32, 24))
    entries = [_make_entry(_snippets(0.), reduced_storage=True),
               _make_entry(_snippets(90.) ** 3 + noise, reduced_storage=True)]
    table = _plot_table(entries[0], _snippets(0.), True)
    table.rows = entries
    with mock.patch.object(plt, 'show'):
        fig, axs = table.plot()
    try:
        assert [ax.get_title() for ax in axs] == ['ds_index', 'ds_pvalue', 'os_index', 'os_pvalue', 'on_off', 'd_qi']
        assert all(sum(p.get_height() for p in ax.patches) == 2 for ax in axs)
    finally:
        plt.close('all')
