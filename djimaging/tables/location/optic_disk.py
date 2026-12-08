"""
This module defines the optic disk table.
Mostly used for location of the recorded field center relative to the optic disk.
"""

import os
import warnings
from abc import abstractmethod

import datajoint as dj
import pandas as pd

from djimaging.utils.dj_storage import relative_store_path
from djimaging.utils.scanm.read_h5_utils import load_h5_table
from djimaging.utils.filesystem_utils import get_file_info_df
from djimaging.utils.scanm import read_smp_utils


class OpticDiskTemplate(dj.Computed):
    database = ""
    _filepath_store = "reference"
    incl_region = False  # One entry per region of the Region table (bind region_table) instead of per experiment

    @property
    def definition(self):
        definition = """
        # location of the recorded field center relative to the optic disk
        # XCoord_um is the relative position from back towards curtain, i.e. larger XCoord_um means closer to curtain
        # YCoord_um is the relative position from left to right, i.e. larger YCoord_um means more right
        -> self.experiment_table
        -> self.raw_params_table
        """
        if self.incl_region:
            if self.region_table is None:
                raise ValueError(f"{self.__class__.__name__}: incl_region requires region_table (the Region table).")
            definition += "    -> self.region_table\n"
        definition += f"""
        ---
        od_fromfile :<filepath@{self._filepath_store}>  # source acquisition file
        odx      :float32            # XCoord_um relative to the optic disk
        ody      :float32            # YCoord_um relative to the optic disk
        odz      :float32            # ZCoord_um relative to the optic disk
        """
        return definition

    @property
    def key_source(self):
        try:
            if self.incl_region:
                return self._regions() * self.raw_params_table.proj()
            return self.experiment_table.proj() * self.raw_params_table.proj()
        except (AttributeError, TypeError):
            pass

    def _regions(self):
        """Regions of the Region table; if field_table is bound, only those that (still) have fields."""
        regions = self.region_table.proj()
        if self.field_table is not None:
            regions = regions & self.field_table.proj()
        return regions

    @property
    @abstractmethod
    def experiment_table(self):
        pass

    @property
    @abstractmethod
    def raw_params_table(self):
        pass

    @property
    @abstractmethod
    def userinfo_table(self):
        pass

    @property
    def region_table(self):  # Optional, only used if incl_region
        return None

    @property
    def field_table(self):  # Optional, only used if incl_region: only regions that (still) have fields
        return None

    def load_exp_file_info_df(self, exp_key, from_raw_data):
        header_path = (self.experiment_table & exp_key).fetch1('header_path')
        data_folder = (self.userinfo_table & exp_key).fetch1("raw_data_dir" if from_raw_data else "pre_data_dir")
        user_dict = (self.userinfo_table & exp_key).fetch1()

        if os.path.isdir(os.path.join(header_path, data_folder)):
            file_info_df = get_file_info_df(os.path.join(header_path, data_folder), user_dict, from_raw_data)
        else:
            warnings.warn(f"Data folder {data_folder} not found for key {exp_key}")
            return pd.DataFrame(), from_raw_data

        if len(file_info_df) > 0:
            file_info_df = file_info_df[file_info_df['kind'] == 'od']

        return file_info_df, from_raw_data

    def make(self, key):
        """Optic disk position from the optic disk recording, else from the header (.ini) file.

        With incl_region, one entry per region: the optic disk recording of the region (region part of the file
        name). If the experiment has only one region, also recordings without a matching region part are used, and
        the header, which has only one optic disk position, is only used then.
        """
        fromfile, odx, ody, odz = None, None, None, None

        if self.incl_region:
            exp_key = {k: v for k, v in key.items() if k != 'region'}
            single_region = len(self._regions() & exp_key) == 1
        else:
            single_region = True

        user_from_raw_data = (self.raw_params_table & key).fetch1('from_raw_data')

        # Try to load optic disk position from the experiment file info
        # First try with default "from_raw_data" value, then try the opposite
        for from_raw_data in [user_from_raw_data, not user_from_raw_data]:
            file_info_df, from_raw_data = self.load_exp_file_info_df(key, from_raw_data=from_raw_data)
            if self.incl_region:
                file_info_df = select_region_od_files(file_info_df, region=key['region'], single_region=single_region)
            if len(file_info_df) > 0:
                if len(file_info_df) > 1:
                    warnings.warn(f"Multiple optic disk files found for {key}. Using the first one:"
                                  f"{list(file_info_df['filepath'])}")
                fromfile = file_info_df['filepath'].iloc[0]
                break

        if fromfile is not None:
            pre_data_dir, raw_data_dir = (self.userinfo_table & key).fetch1("pre_data_dir", "raw_data_dir")
            odx, ody, odz = load_od_pos_from_file(
                fromfile, from_raw_data, fallback_raw=True, pre_data_dir=pre_data_dir, raw_data_dir=raw_data_dir)
        elif (self.experiment_table().ExpInfo & key).fetch1("od_ini_flag") == 1:
            # The header has one optic disk position, it cannot be assigned to one of several regions.
            if not single_region:
                warnings.warn(f"No optic disk recording for {key}, and the header position is not used because the "
                              f"experiment has several regions.")
                return
            odx, ody, odz = (self.experiment_table().ExpInfo & key).fetch1("odx", "ody", "odz")
            fromfile = os.path.join(*(self.experiment_table & key).fetch1("header_path", "header_name"))
        else:
            warnings.warn(f'No optic disk information found for {key}')
            return

        loc_key = key.copy()
        loc_key["odx"] = odx
        loc_key["ody"] = ody
        loc_key["odz"] = odz
        loc_key["od_fromfile"] = relative_store_path(fromfile, self._filepath_store)

        self.insert1(loc_key)


def select_region_od_files(file_info_df: pd.DataFrame, region: str, single_region: bool) -> pd.DataFrame:
    """Optic disk files of a region: the region part of the file name ('N/A' if none, as in Field) equals `region`.
    If no file matches and the experiment has only one region, all optic disk files belong to it."""
    if len(file_info_df) == 0:
        return file_info_df
    if 'region' in file_info_df:
        file_regions = file_info_df['region'].fillna('N/A')
    else:
        file_regions = pd.Series('N/A', index=file_info_df.index)
    match = file_info_df[file_regions == region]
    if len(match) == 0 and single_region:
        return file_info_df
    return match


def load_od_pos_from_file(filepath, from_raw_data, fallback_raw=True, raw_data_dir='Raw', pre_data_dir='Pre'):
    if from_raw_data:
        odx, ody, odz = load_od_pos_from_smp_file(filepath)
    else:
        try:
            odx, ody, odz = load_od_pos_from_h5_file(filepath)
        except OSError as e:
            if fallback_raw:
                try:
                    odx, ody, odz = load_od_pos_from_smp_file(
                        _raw_filepath(filepath, raw_data_dir=raw_data_dir, pre_data_dir=pre_data_dir))
                except:
                    raise e
            else:
                raise e
    return odx, ody, odz


def _raw_filepath(filepath, raw_data_dir='Raw', pre_data_dir='Pre'):
    """Raw file of a pre-processed file: <exp>/<pre_data_dir>/SMP_<name>.h5 -> <exp>/<raw_data_dir>/<name>.smp.

    Only the folder and the file name are changed; the separators of `filepath` are kept.
    """
    filepath = str(filepath)
    folder, filename = os.path.split(filepath)
    head = filepath[:len(filepath) - len(filename)]  # folder including its trailing separator
    if os.path.basename(folder) == pre_data_dir:
        head = head[:len(head) - len(pre_data_dir) - 1] + raw_data_dir + head[-1]
    name = os.path.splitext(filename)[0]
    name = name[len('SMP_'):] if name.startswith('SMP_') else name
    return head + name + '.smp'


def load_od_pos_from_h5_file(filepath):
    wparams = load_h5_table('wParamsNum', filename=filepath, lower_keys=True)
    odx, ody, odz = wparams['xcoord_um'], wparams['ycoord_um'], wparams['zcoord_um']
    return odx, ody, odz


def load_od_pos_from_smp_file(filepath):
    wparams = read_smp_utils.load_wparams(filepath, return_file=False)
    odx, ody, odz = wparams['xcoord_um'], wparams['ycoord_um'], wparams['zcoord_um']
    return odx, ody, odz
