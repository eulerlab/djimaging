"""StimulusTemplate methods (check_trial_info, check_alias, add_*) with a fake relation instead of a database."""
import warnings

import numpy as np
import pytest

from djimaging.tables.core import stimulus as stim_mod
from djimaging.tables.core.stimulus import (
    CHIRP_SNIPPET_BASE_DT, MOVINGBAR_SNIPPET_BASE_DT, MOVINGBAR_TRIGGER_DELAY, StimulusTemplate, check_trial_info)

MB_DIRS = [0, 180, 45, 225, 90, 270, 135, 315]
NOISE_A2S = {'x': '+y', 'y': '+x'}


class FakeStimulus:
    """Stand-in for a Stimulus table: stores inserted rows; ``self - [dict(stim_name=...)]`` drops those rows."""

    _filepath_store = "reference"
    check_alias = StimulusTemplate.check_alias
    add_stimulus = StimulusTemplate.add_stimulus
    add_nostim = StimulusTemplate.add_nostim
    add_noise = StimulusTemplate.add_noise
    add_chirp = StimulusTemplate.add_chirp
    add_movingbar = StimulusTemplate.add_movingbar

    def __init__(self, rows=None):
        self.rows = [dict(r) for r in (rows or [])]
        self.inserted = []

    def __sub__(self, restrictions):
        names = {r['stim_name'] for r in restrictions}
        return FakeStimulus([r for r in self.rows if r['stim_name'] not in names])

    def to_arrays(self, attr):
        return np.array([r[attr] for r in self.rows], dtype=object)

    def insert1(self, row, skip_duplicates=False):
        if any(r['stim_name'] == row['stim_name'] for r in self.rows):
            if skip_duplicates:
                return
            raise ValueError(f"Duplicate entry {row['stim_name']}")
        self.inserted.append(dict(row))
        self.rows.append(dict(row))


def _row(tab):
    assert len(tab.inserted) == 1
    return tab.inserted[0]


# ---------------------------------------------------------------- check_trial_info

def test_check_trial_info_valid_moving_bar_and_group():
    mb = [dict(name=d, ntrigger=1) for d in MB_DIRS]
    assert check_trial_info(mb, ntrigger_rep=1) == mb
    groups = [dict(name='a', ntrigger=3), dict(name='b', ntrigger=2, ntrigger_split=1)]
    assert check_trial_info(groups, ntrigger_rep=5) == groups


@pytest.mark.parametrize('trial_info', [None, [], (dict(name='a', ntrigger=1),), 'a', dict(name='a', ntrigger=1)])
def test_check_trial_info_rejects_non_list_or_empty(trial_info):
    with pytest.raises(TypeError):
        check_trial_info(trial_info, ntrigger_rep=1)


def test_check_trial_info_accepts_object_array():
    arr = np.empty(2, dtype=object)
    arr[:] = [dict(name='a', ntrigger=1), dict(name='b', ntrigger=1)]
    assert len(check_trial_info(arr, ntrigger_rep=2)) == 2


def test_check_trial_info_rejects_nested_lists():
    with pytest.raises(TypeError):
        check_trial_info([[dict(name='a', ntrigger=1)]], ntrigger_rep=1)


@pytest.mark.parametrize('trial', [dict(name='a'), dict(ntrigger=1), dict(name='a', ntrigger=1, foo=2)])
def test_check_trial_info_rejects_missing_or_unknown_keys(trial):
    with pytest.raises(ValueError):
        check_trial_info([trial], ntrigger_rep=1)


@pytest.mark.parametrize('key, value', [('ntrigger', 0), ('ntrigger', -1), ('ntrigger', 1.5),
                                        ('ntrigger_split', 0), ('ntrigger_split', 0.5)])
def test_check_trial_info_rejects_non_positive_integers(key, value):
    trial = dict(name='a', ntrigger=1)
    trial[key] = value
    with pytest.raises(ValueError):
        check_trial_info([trial], ntrigger_rep=1)


@pytest.mark.parametrize('ntrigger_rep', [0, 2, 4])
def test_check_trial_info_total_must_match_ntrigger_rep(ntrigger_rep):
    with pytest.raises(ValueError, match='must match'):
        check_trial_info([dict(name='a', ntrigger=3)], ntrigger_rep=ntrigger_rep)


def test_check_trial_info_ntrigger_rep_one_skips_total_check():
    # ntrigger_rep == 1: one snippet per trial, the total is the number of trials per repetition
    assert len(check_trial_info([dict(name='a', ntrigger=1)] * 8, ntrigger_rep=1)) == 8


def test_check_trial_info_accepts_numpy_integers():
    trial_info = [dict(name='a', ntrigger=np.int64(2)), dict(name='b', ntrigger=np.int32(1))]
    assert check_trial_info(trial_info, ntrigger_rep=np.int64(3)) == trial_info


@pytest.mark.xfail(strict=True, reason="BUG: integral float ntrigger (2.0) is accepted and stored as float; "
                                       "split_trace_by_group_reps then indexes triggertimes with it and crashes")
def test_check_trial_info_returns_int_ntrigger():
    out = check_trial_info([dict(name='a', ntrigger=2.0, ntrigger_split=np.float64(1.0))], ntrigger_rep=2)
    assert type(out[0]['ntrigger']) is int
    assert type(out[0]['ntrigger_split']) is int


# ---------------------------------------------------------------- check_alias

def test_check_alias_rejects_shared_token():
    tab = FakeStimulus([dict(stim_name='chirp', alias='chirp_gchirp')])
    with pytest.raises(AssertionError, match='gchirp'):
        tab.check_alias('foo_gchirp', stim_name='chirp2')


def test_check_alias_allows_same_stimulus_and_substrings():
    tab = FakeStimulus([dict(stim_name='chirp', alias='chirp_gchirp')])
    tab.check_alias('chirp_gchirp', stim_name='chirp')  # re-inserting the same stimulus
    tab.check_alias('lchirp_chirpy', stim_name='lchirp')  # tokens only, no substring match


@pytest.mark.xfail(strict=True, reason="BUG: check_alias compares case-sensitively although aliases are stored "
                                       "lowercase and are 'not case sensitive'; 'Chirp' passes and duplicates 'chirp'")
def test_check_alias_is_case_insensitive():
    tab = FakeStimulus([dict(stim_name='chirp', alias='chirp_gchirp')])
    with pytest.raises(AssertionError):
        tab.check_alias('Chirp_X', stim_name='chirp2')


# ---------------------------------------------------------------- add_stimulus

def test_add_stimulus_defaults_and_types():
    tab = FakeStimulus()
    tab.add_stimulus('s', alias='Foo_BAR', ntrigger_rep=np.float64(3.0), isrepeated=np.True_,
                     framerate=np.float32(0.))
    row = _row(tab)
    assert row['alias'] == 'foo_bar'
    assert row['ntrigger_rep'] == 3 and type(row['ntrigger_rep']) is int
    assert row['isrepeated'] == 1 and type(row['isrepeated']) is int
    assert row['framerate'] == 0
    for k in ('stim_path', 'snippet_base_dt', 'trial_info', 'stim_trace', 'stim_dict'):
        assert row[k] is None
    assert row['stim_family'] == '' and row['commit_id'] == ''


@pytest.mark.parametrize('kw', [dict(ntrigger_rep=2.5), dict(isrepeated=0.5)])
def test_add_stimulus_rejects_non_integers(kw):
    with pytest.raises(AssertionError):
        FakeStimulus().add_stimulus('s', alias='s', **kw)


def test_add_stimulus_alias_check_and_bypass():
    tab = FakeStimulus([dict(stim_name='a', alias='x_y')])
    with pytest.raises(AssertionError):
        tab.add_stimulus('b', alias='y_z')
    tab.add_stimulus('b', alias='y_z', unique_alias=False)
    assert tab.inserted[-1]['stim_name'] == 'b'


def test_add_stimulus_skip_duplicates_passed_on():
    tab = FakeStimulus()
    tab.add_stimulus('s', alias='s')
    tab.add_stimulus('s', alias='s', skip_duplicates=True)
    assert len(tab.inserted) == 1
    with pytest.raises(ValueError):
        tab.add_stimulus('s', alias='s')


def test_add_stimulus_warns_on_none_in_stim_dict():
    tab = FakeStimulus()
    with pytest.warns(UserWarning, match='spatialextent'):
        tab.add_stimulus('s', alias='s', stim_dict=dict(spatialextent=None, other=1))


def test_add_stimulus_validates_trial_info():
    tab = FakeStimulus()
    with pytest.raises(ValueError, match='must match'):
        tab.add_stimulus('s', alias='s', ntrigger_rep=3, trial_info=[dict(name='a', ntrigger=2)])
    assert tab.inserted == []


@pytest.fixture
def reference_store(tmp_path):
    """A DataJoint config with a local reference store (restored afterwards)."""
    old = stim_mod.dj.config['stores']
    stim_mod.dj.config['stores'] = {'filepath_default': 'reference',
                                    'reference': {'protocol': 'file', 'location': str(tmp_path)}}
    try:
        yield tmp_path
    finally:
        stim_mod.dj.config['stores'] = old


def test_add_stimulus_stim_path_relative_to_store(reference_store):
    tab = FakeStimulus()
    tab.add_stimulus('a', alias='a', stim_path=reference_store / 'stims' / 'noise.h5')
    tab.add_stimulus('b', alias='b', stim_path='')
    tab.add_stimulus('c', alias='c', stim_path='stims/chirp.h5')
    assert tab.inserted[0]['stim_path'] == 'stims/noise.h5'
    assert tab.inserted[1]['stim_path'] is None
    assert tab.inserted[2]['stim_path'] == 'stims/chirp.h5'
    with pytest.raises(ValueError, match='escapes'):
        tab.add_stimulus('d', alias='d', stim_path='../noise.h5')
    with pytest.raises(ValueError, match='outside'):
        tab.add_stimulus('e', alias='e', stim_path=reference_store.parent / 'noise.h5')


def test_add_nostim():
    tab = FakeStimulus()
    tab.add_nostim()
    row = _row(tab)
    assert row['stim_name'] == 'nostim' and row['alias'] == 'nostim_none'
    assert row['framerate'] == 0 and row['ntrigger_rep'] == 0 and row['isrepeated'] == 0
    tab.add_nostim(skip_duplicates=True)
    assert len(tab.inserted) == 1


# ---------------------------------------------------------------- add_noise

def test_add_noise_stim_dict():
    tab = FakeStimulus()
    stim_trace = np.zeros((1500, 15, 20))
    tab.add_noise(pix_n_x=20, pix_n_y=15, pix_scale_x_um=30, pix_scale_y_um=30, n_colors=2,
                  offset_x_um=-10., offset_y_um=5., array_to_screen=NOISE_A2S, stim_trace=stim_trace,
                  nframes_per_trigger=2, stim_hash_list=['h1'], stim_name_list=['noise_30um'])
    row = _row(tab)
    assert row['stim_name'] == 'noise' and row['stim_family'] == 'noise'
    assert row['framerate'] == 5. and row['ntrigger_rep'] == 1500 and row['isrepeated'] == 0
    assert row['alias'] == 'dn_noise_dn30m_noise30m'
    assert row['stim_trace'] is stim_trace
    assert row['stim_dict'] == dict(nframes_per_trigger=2, n_colors=2, pix_n_x=20, pix_n_y=15, pix_scale_x_um=30,
                                    pix_scale_y_um=30, offset_x_um=-10., offset_y_um=5., array_to_screen=NOISE_A2S,
                                    stim_hash_list=['h1'], stim_name_list=['noise_30um'])
    assert row['stim_dict']['array_to_screen'] is not NOISE_A2S  # copied


def test_add_noise_missing_offsets_warn_and_default_to_zero():
    tab = FakeStimulus()
    with pytest.warns(UserWarning, match='offset not set'):
        tab.add_noise(alias='n', pix_scale_x_um=20, array_to_screen=NOISE_A2S)
    sd = _row(tab)['stim_dict']
    assert sd['offset_x_um'] == 0 and sd['offset_y_um'] == 0
    assert 'pix_n_x' not in sd and 'n_colors' not in sd and 'locations_cats' not in sd


def test_add_noise_no_warning_with_offsets():
    tab = FakeStimulus()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        tab.add_noise(alias='n', offset_x_um=0, offset_y_um=0, locations_cats=['a', 'b'])
    assert _row(tab)['stim_dict']['locations_cats'] == ['a', 'b']


@pytest.mark.parametrize('a2s, exc', [({'x': '+x', 'y': '+x'}, ValueError), ({'x': '+y'}, KeyError)])
def test_add_noise_invalid_array_to_screen(a2s, exc):
    tab = FakeStimulus()
    with pytest.raises(exc):
        tab.add_noise(alias='n', offset_x_um=0, offset_y_um=0, array_to_screen=a2s)
    assert tab.inserted == []


def test_add_noise_rejects_string_log_identifiers():
    with pytest.raises(TypeError):
        FakeStimulus().add_noise(alias='n', offset_x_um=0, offset_y_um=0, stim_hash_list='abc')


# ---------------------------------------------------------------- add_chirp

def test_add_chirp_defaults():
    tab = FakeStimulus()
    tab.add_chirp(spatialextent=1000)
    row = _row(tab)
    assert row['stim_name'] == 'chirp' and row['stim_family'] == 'chirp'
    assert row['alias'] == 'chirp_gchirp_globalchirp_lchirp_localchirp'
    assert row['framerate'] == 60. and row['ntrigger_rep'] == 2 and row['isrepeated'] == 1
    assert row['snippet_base_dt'] == pytest.approx(CHIRP_SNIPPET_BASE_DT) == pytest.approx(1.024)
    assert row['stim_dict'] == dict(spatialextent=1000)
    assert row['trial_info'] is None


def test_add_chirp_without_spatialextent_warns():
    tab = FakeStimulus()
    with pytest.warns(UserWarning, match='spatialextent'):
        tab.add_chirp(snippet_base_dt=None, stim_name_list=['RGC_Chirp'])
    row = _row(tab)
    assert row['snippet_base_dt'] is None
    assert row['stim_dict'] == dict(spatialextent=None, stim_name_list=['RGC_Chirp'])


def test_add_chirp_and_movingbar_default_aliases_do_not_collide():
    tab = FakeStimulus()
    tab.add_chirp(spatialextent=1000)
    tab.add_movingbar(bardx=300, bardy=1000, velumsec=1000, tmovedurs=4.)
    tab.add_nostim()
    assert [r['stim_name'] for r in tab.inserted] == ['chirp', 'movingbar', 'nostim']


def test_second_chirp_needs_own_alias():
    tab = FakeStimulus()
    tab.add_chirp(spatialextent=1000)
    with pytest.raises(AssertionError):
        tab.add_chirp(stim_name='chirp2', spatialextent=300)
    tab.add_chirp(stim_name='chirp2', spatialextent=300, alias='chirp2_smallchirp')


# ---------------------------------------------------------------- add_movingbar

def test_add_movingbar_defaults():
    tab = FakeStimulus()
    tab.add_movingbar(bardx=300, bardy=1000, velumsec=1000, tmovedurs=4.)
    row = _row(tab)
    assert row['stim_name'] == 'movingbar' and row['alias'] == 'mb_mbar_bar_movingbar'
    assert row['ntrigger_rep'] == 1 and row['isrepeated'] == 1 and row['framerate'] == 60.
    assert row['snippet_base_dt'] == pytest.approx(MOVINGBAR_SNIPPET_BASE_DT)
    # Directions in degrees, in the order of the standard script (opposite directions consecutive)
    assert row['trial_info'] == [dict(name=d, ntrigger=1) for d in MB_DIRS]
    assert sorted(t['name'] for t in row['trial_info']) == list(range(0, 360, 45))
    assert row['stim_dict'] == dict(bardx=300, bardy=1000, velumsec=1000, tmovedurs=4.,
                                    trigger_delay=pytest.approx(MOVINGBAR_TRIGGER_DELAY))


def test_add_movingbar_options():
    tab = FakeStimulus()
    trial_info = [dict(name=d, ntrigger=1) for d in (90, 270)]
    with pytest.warns(UserWarning):  # bar geometry None
        tab.add_movingbar(trial_info=trial_info, trigger_delay=None, snippet_base_dt=None,
                          stim_dict_other=dict(tmovedurs=3., n_reps=3), stim_hash_list=['h'])
    row = _row(tab)
    assert row['trial_info'] == trial_info
    assert row['snippet_base_dt'] is None
    assert 'trigger_delay' not in row['stim_dict']
    assert row['stim_dict']['tmovedurs'] == 3. and row['stim_dict']['n_reps'] == 3
    assert row['stim_dict']['stim_hash_list'] == ['h']


def test_add_movingbar_trial_info_must_match_ntrigger_rep():
    with pytest.raises(ValueError, match='must match'):
        FakeStimulus().add_movingbar(ntrigger_rep=2, bardx=1, bardy=1, velumsec=1, tmovedurs=1,
                                     trial_info=[dict(name=0, ntrigger=1)] * 3)
