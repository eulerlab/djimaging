"""
High resolution stack images.

Example usage:

from djimaging.tables import misc

@schema
class HighRes(misc.HighResTemplate):
    field_table = Field
    experiment_table = Experiment
    userinfo_table = UserInfo
    raw_params_table = RawDataParams

    class StackAverages(misc.HighResTemplate.StackAverages):
        pass
"""
import os
import warnings
from abc import abstractmethod
from copy import deepcopy

import datajoint as dj
import numpy as np
import pandas as pd

from djimaging.utils.dj_storage import load_array, relative_store_path
from djimaging.utils.dj_utils import get_primary_key
from djimaging.utils.plot_utils import plot_field
from djimaging.utils.scanm.recording import ScanMRecording
from djimaging.tables.core.setup_params import RecordingSetupMixin


class HighResTemplate(RecordingSetupMixin, dj.Computed):
    """DataJoint computed table template for high-resolution stack metadata and averages."""

    database = ""
    _filepath_store = "reference"
    _fallback_to_raw = True  # If h5 not available, try to load from raw data

    incl_region = True  # Include region as primary key?
    incl_cond1 = True  # Include condition 1 as primary key?
    incl_cond2 = False  # Include condition 2 as primary key?
    incl_cond3 = False  # Include condition 3 as primary key?

    @property
    def definition(self) -> str:
        definition = """
        # High resolution stack information.
        -> self.field_table
        """

        if self.incl_region and not self.field_table.incl_region:
            definition += "    region   :varchar(16)    # region (e.g. LR or RR)\n"
        if self.incl_cond1 and not self.field_table.incl_cond1:
            definition += "    cond1    :varchar(16)    # condition (pharmacological or other)\n"
        if self.incl_cond2 and not self.field_table.incl_cond2:
            definition += "    cond2    :varchar(16)    # condition (pharmacological or other)\n"
        if self.incl_cond3 and not self.field_table.incl_cond3:
            definition += "    cond3    :varchar(16)    # condition (pharmacological or other)\n"

        definition += f"""
        ---
        highres_file :<filepath@{self._filepath_store}>  # source acquisition file (e.g. HDF5)
        absx: float32  # absolute position of the center (of the cropped field) in the x axis as recorded by ScanM
        absy: float32  # absolute position of the center (of the cropped field) in the y axis as recorded by ScanM
        absz: float32  # absolute position of the center (of the cropped field) in the z axis as recorded by ScanM
        scan_type: enum('xy', 'xz', 'xyz')  # Type of scan
        npixartifact : int64         # number of pixel with light artifact
        nxpix: int64                 # number of pixels in x
        nypix: int64                 # number of pixels in y
        nzpix: int64                 # number of pixels in z
        nxpix_offset: int64          # number of offset pixels in x
        nxpix_retrace: int64         # number of retrace pixels in x
        pixel_size_um :float32                # width of a pixel in um (also height if y is second dimension)
        z_step_um = NULL :float32             # z-step in um
        nframes: int64               # number of pixels in time
        """
        return definition

    @property
    def new_primary_keys(self):
        """Primary keys that will be added in this table with respect to the field table."""
        new_primary_keys = []
        if self.incl_region and not self.field_table.incl_region:
            new_primary_keys.append('region')
        if self.incl_cond1 and not self.field_table.incl_cond1:
            new_primary_keys.append('cond1')
        if self.incl_cond2 and not self.field_table.incl_cond2:
            new_primary_keys.append('cond2')
        if self.incl_cond3 and not self.field_table.incl_cond3:
            new_primary_keys.append('cond3')
        return new_primary_keys

    @property
    def key_source(self):
        try:
            return self.field_table.proj()
        except (AttributeError, TypeError):
            pass

    @property
    @abstractmethod
    def field_table(self):
        pass

    @property
    @abstractmethod
    def experiment_table(self):
        pass

    @property
    @abstractmethod
    def userinfo_table(self):
        pass

    @property
    @abstractmethod
    def raw_params_table(self):
        pass

    class StackAverages(dj.Part):
        @property
        def definition(self):
            definition = """
            # Stack median (over time of the available channels)
            -> master
            ch_name : varchar(191)  # name of the channel
            ---
            ch_average :<npy@processed>  # Stack median over time
            """
            return definition

    def load_field_stim_file_info_df(self, field_key: dict):
        """Load file info for a given field + stimulus combination.

        Args:
            field_key: DataJoint primary key dict identifying the field entry.

        Returns:
            A pandas DataFrame with file information filtered to the given field key,
            with default values applied for any condition/region columns not present
            in the underlying field table.
        """
        from_raw_data = (self.raw_params_table & field_key).fetch1('from_raw_data')
        file_info_df = self.field_table().load_exp_file_info_df(field_key, filter_kind='hr')

        if len(file_info_df) == 0 and (not from_raw_data) and self._fallback_to_raw:
            file_info_df = self.field_table().load_exp_file_info_df(field_key, filter_kind='hr', from_raw_data=True)

        if len(file_info_df) == 0:  # No highres file (may have no columns, e.g. if there is no raw data folder)
            return pd.DataFrame(columns=['filepath'] + list(self.new_primary_keys))

        for new_key in self.field_table().new_primary_keys:
            file_info_df = file_info_df[file_info_df[new_key] == field_key[new_key]]

        # Set defaults
        if self.incl_cond1 and not self.field_table.incl_cond1:
            if 'cond1' in file_info_df:
                file_info_df['cond1'] = file_info_df['cond1'].fillna('control')
            else:
                file_info_df['cond1'] = 'control'
        if self.incl_cond2 and not self.field_table.incl_cond2:
            if 'cond2' in file_info_df:
                file_info_df['cond2'] = file_info_df['cond2'].fillna('control')
            else:
                file_info_df['cond2'] = 'control'
        if self.incl_cond3 and not self.field_table.incl_cond3:
            if 'cond3' in file_info_df:
                file_info_df['cond3'] = file_info_df['cond3'].fillna('control')
            else:
                file_info_df['cond3'] = 'control'
        if self.incl_region and not self.field_table.incl_region:
            if 'region' in file_info_df:
                file_info_df['region'] = file_info_df['region'].fillna('N/A')
            else:
                file_info_df['region'] = 'N/A'

        return file_info_df

    def make(self, key: dict, verboselvl: int = 0) -> None:
        """Populate the high-resolution stack entries for a given field key.

        Args:
            key: DataJoint primary key dict identifying the field entry.
            verboselvl: Verbosity level. 0 = silent, 1 = progress messages,
                >1 = additional detail.
        """
        setup_kwargs = self.recording_setup_kwargs(key)

        file_info_df = self.load_field_stim_file_info_df(field_key=key)
        if len(self.new_primary_keys) > 0:
            pres_dfs = file_info_df.groupby(self.new_primary_keys)
        else:
            pres_dfs = [(None, file_info_df)]

        if verboselvl > 0:
            print(f"Processing {len(pres_dfs)} highres files for {key}")

        for pres_info, pres_df in pres_dfs:
            if len(pres_df) == 0:
                if verboselvl > 1:
                    print(f"No highres files found in {pres_df}.")
                continue

            if len(self.new_primary_keys) > 0:
                pres_key = {**dict(zip(self.new_primary_keys, pres_info)), **key}
            else:
                pres_key = key

            if len(pres_df) > 1:
                if verboselvl >= 0:
                    warnings.warn(f"More than one highres file found for {pres_key}. Using the first one.")
            filepath = pres_df.iloc[0].filepath
            try:
                self._add_entry(pres_key, filepath=filepath, setup_kwargs=setup_kwargs)
            except OSError as e:  # e.g. corrupt .h5 file: use the .smp file of the same recording if there is one
                raw_filepath = self._raw_file_of(key, filepath) if self._fallback_to_raw else None
                if raw_filepath is None:
                    raise
                warnings.warn(f"Cannot read highres file {filepath} ({e}). Using {raw_filepath} instead.")
                self._add_entry(pres_key, filepath=raw_filepath, setup_kwargs=setup_kwargs)

    def _raw_file_of(self, field_key: dict, filepath: str) -> str | None:
        """The .smp file of the same recording as the .h5 file `filepath` (`SMP_<name>.h5` <-> `<name>.smp`).

        Returns None if `filepath` is not an .h5 file or there is no such .smp file among the raw highres files.
        """
        name, ext = os.path.splitext(os.path.basename(str(filepath)))
        if ext.lower() != '.h5':
            return None
        name = name[4:] if name.lower().startswith('smp_') else name
        raw_df = self.field_table().load_exp_file_info_df(field_key, filter_kind='hr', from_raw_data=True)
        for raw_filepath in (raw_df['filepath'] if 'filepath' in raw_df else []):
            raw_name, raw_ext = os.path.splitext(os.path.basename(str(raw_filepath)))
            if raw_ext.lower() == '.smp' and raw_name.lower() == name.lower():
                return str(raw_filepath)
        return None

    def _add_entry(self, key: dict, filepath: str, setup_kwargs: dict) -> None:
        """Load data, create key and insert entry.

        Args:
            key: DataJoint primary key dict for the high-resolution entry.
            filepath: Path to the recording file (e.g. an h5 file).
            setup_kwargs: Setup parameters for `ScanMRecording` (`recording_setup_kwargs`).
        """
        rec = ScanMRecording(filepath=filepath, **setup_kwargs)
        hr_entry, avg_entries = self._complete_keys(key, rec)

        self.insert1(hr_entry)
        for avg_key in avg_entries:
            (self.StackAverages & key).insert1(avg_key, allow_direct_insert=True)

    def _complete_keys(self, base_key: dict, rec) -> tuple:
        """Build the high-resolution entry dict and per-channel average entry dicts.

        Args:
            base_key: DataJoint primary key dict to extend with recording metadata.
            rec: A ``ScanMRecording`` instance containing the loaded recording data.

        Returns:
            A 2-tuple ``(hr_entry, avg_entries)`` where ``hr_entry`` is the dict
            to insert into the master table and ``avg_entries`` is a list of dicts
            to insert into ``StackAverages``.
        """
        hr_entry = deepcopy(base_key)
        hr_entry["highres_file"] = relative_store_path(rec.filepath, self._filepath_store)

        hr_entry["absx"] = rec.pos_x_um
        hr_entry["absy"] = rec.pos_y_um
        hr_entry["absz"] = rec.pos_z_um
        hr_entry["scan_type"] = rec.scan_type
        hr_entry["npixartifact"] = rec.pix_n_artifact
        hr_entry["nxpix"] = rec.pix_nx
        hr_entry["nypix"] = rec.pix_ny
        hr_entry["nzpix"] = rec.pix_nz
        hr_entry["nxpix_offset"] = rec.pix_n_line_offset
        hr_entry["nxpix_retrace"] = rec.pix_n_retrace
        hr_entry["pixel_size_um"] = rec.pix_dx_um
        hr_entry["z_step_um"] = rec.pix_dz_um
        hr_entry["nframes"] = rec.ch_n_frames

        # get stack avgs
        avg_entries = []
        for name, stack in rec.ch_stacks.items():
            avg_entry = deepcopy(base_key)
            avg_entry["ch_name"] = name
            avg_entry["ch_average"] = np.nanmedian(stack, 2)
            avg_entries.append(avg_entry)

        return hr_entry, avg_entries

    def plot1(self, key: dict = None, figsize: tuple = (8, 4), gamma: float = 0.7) -> None:
        key = get_primary_key(table=self, key=key)

        scan_type = (self & key).fetch1('scan_type')
        data_name, alt_name = self.userinfo_table().get_stack_names(key)
        main_ch_average = load_array((self.StackAverages & key & dict(ch_name=data_name)).fetch1('ch_average'))
        try:
            alt_ch_average = load_array(
                (self.StackAverages & key & dict(ch_name=alt_name)).fetch1('ch_average'))
        except dj.DataJointError:
            alt_ch_average = np.full_like(main_ch_average, np.nan)
        plot_field(main_ch_average, alt_ch_average, scan_type=scan_type,
                   roi_mask=None, title=key, figsize=figsize, gamma=gamma)
