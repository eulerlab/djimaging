"""HighResTemplate.make without a database: no highres file, and fallback to the .smp file if the .h5 is unreadable."""
import pandas as pd
import pytest

from djimaging.tables.misc import HighResTemplate
from tests.tables._fake_dj import FakeRel, make_fake

KEY = dict(experimenter='synthetic', date='2099-01-01', exp_num=1, raw_id=1, field='GCL1', region='RR')
PRE = '/data/20990101/1/Pre'
RAW = '/data/20990101/1/Raw'


def _df(filepaths):
    return pd.DataFrame([dict(filepath=f, field='GCL1', region='RR', cond1='control', kind='hr', mask_order=1)
                         for f in filepaths])


class FieldTable(FakeRel):
    """`load_exp_file_info_df` returns the given tables for the .h5 (Pre) and .smp (Raw) files."""

    incl_region = True
    incl_cond1 = False
    incl_cond2 = False
    incl_cond3 = False
    new_primary_keys = ['field', 'region']

    def __init__(self, pre_df, raw_df):
        super().__init__()
        self.pre_df, self.raw_df = pre_df, raw_df

    def load_exp_file_info_df(self, key, filter_kind=None, from_raw_data=None):
        return (self.raw_df if from_raw_data else self.pre_df).copy()


def _fake(pre_df, raw_df, unreadable=()):
    fake = make_fake(HighResTemplate, ['make', 'load_field_stim_file_info_df', '_raw_file_of', 'new_primary_keys'],
                     raw_params_table=FakeRel(dict(from_raw_data=0)), field_table=FieldTable(pre_df, raw_df),
                     incl_region=True, incl_cond1=True, incl_cond2=False, incl_cond3=False, _fallback_to_raw=True,
                     recording_setup_kwargs=lambda key: {})
    fake.added = []

    def _add_entry(key, filepath, setup_kwargs):
        if filepath in unreadable:
            raise OSError("Unable to synchronously open file (file signature not found)")
        fake.added.append((key, filepath))

    fake._add_entry = _add_entry
    return fake


@pytest.mark.parametrize('raw_df', [pd.DataFrame(), _df([])], ids=['no_raw_folder', 'no_raw_hr_file'])
def test_make_without_highres_file(raw_df):
    fake = _fake(pre_df=_df([]), raw_df=raw_df)
    fake.make(KEY)  # formerly KeyError: 'field'
    assert fake.added == []


def test_make_uses_h5():
    fake = _fake(pre_df=_df([f'{PRE}/SMP_M1_RR_GCL1_512.h5']), raw_df=_df([f'{RAW}/M1_RR_GCL1_512.smp']))
    fake.make(KEY)
    assert fake.added == [(dict(KEY, cond1='control'), f'{PRE}/SMP_M1_RR_GCL1_512.h5')]


def test_make_falls_back_to_raw_without_h5():
    fake = _fake(pre_df=_df([]), raw_df=_df([f'{RAW}/M1_RR_GCL1_512.smp']))
    fake.make(KEY)
    assert fake.added == [(dict(KEY, cond1='control'), f'{RAW}/M1_RR_GCL1_512.smp')]


def test_make_falls_back_to_smp_if_h5_unreadable():
    h5 = f'{PRE}/SMP_M1_RR_GCL1_512.h5'
    fake = _fake(pre_df=_df([h5]), raw_df=_df([f'{RAW}/M1_RR_GCL1_HR.smp', f'{RAW}/m1_rr_gcl1_512.SMP']),
                 unreadable=[h5])
    with pytest.warns(UserWarning, match='Cannot read highres file'):
        fake.make(KEY)
    assert fake.added == [(dict(KEY, cond1='control'), f'{RAW}/m1_rr_gcl1_512.SMP')]


def test_make_raises_if_h5_unreadable_and_no_smp():
    h5 = f'{PRE}/SMP_M1_RR_GCL1_512.h5'
    fake = _fake(pre_df=_df([h5]), raw_df=pd.DataFrame(), unreadable=[h5])
    with pytest.raises(OSError):
        fake.make(KEY)
