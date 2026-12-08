import os
import warnings
from abc import abstractmethod
from copy import deepcopy
from typing import Optional

import datajoint as dj
import numpy as np
import pandas as pd

from djimaging.utils.dj_storage import load_array, relative_store_path
from djimaging.utils.filesystem_utils import get_file_info_df, lower_case_cond_columns
from djimaging.utils.dj_utils import get_primary_key
from djimaging.utils.plot_utils import plot_field
from djimaging.utils.scanm.recording import ScanMRecording
from djimaging.tables.core.setup_params import RecordingSetupMixin


class NoReadableFileError(OSError):
    """None of the files of a field can be loaded (e.g. corrupt files). The field is skipped."""


class FieldTemplate(RecordingSetupMixin, dj.Computed):
    database = ""
    _filepath_store = "reference"
    incl_region = True  # Include region as primary key?
    incl_cond1 = False  # Include condition 1 as primary key?
    incl_cond2 = False  # Include condition 2 as primary key?
    incl_cond3 = False  # Include condition 3 as primary key?
    # Lower-case the conditions of the file names (cond1-3), so that e.g. 'C1' and 'c1' are one condition. Used by
    # Field, Presentation, RoiMask, HighRes (via `load_exp_file_info_df`) and ExpHistoryField. Changing it for a
    # populated schema changes primary keys: repopulate Presentation (and Field if it includes conditions).
    lower_case_conds = False

    @property
    def definition(self):
        definition = """
        # Recording fields
        -> self.experiment_table
        -> self.raw_params_table
        field   :varchar(32)          # string identifying files corresponding to field
        """

        if self.incl_region:
            if self.region_table is not None:
                definition += "    -> self.region_table\n"
            else:  # Legacy: region defined here, other tables with their own region cannot be joined with Field
                definition += "    region   :varchar(16)    # region (e.g. LR or RR)\n"
        if self.incl_cond1:
            definition += "    cond1    :varchar(16)    # condition (pharmacological or other)\n"
        if self.incl_cond2:
            definition += "    cond2    :varchar(16)    # condition (pharmacological or other)\n"
        if self.incl_cond3:
            definition += "    cond3    :varchar(16)    # condition (pharmacological or other)\n"

        definition += f"""
        ---
        field_data_file: <filepath@{self._filepath_store}>  # source acquisition file
        absx: float32  # absolute position of the center (of the cropped field) in the x axis as recorded by ScanM
        absy: float32  # absolute position of the center (of the cropped field) in the y axis as recorded by ScanM
        absz: float32  # absolute position of the center (of the cropped field) in the z axis as recorded by ScanM
        scan_type: enum('xy', 'xz', 'xyz')  # Type of scan
        npixartifact : int64         # Number of pixel with light artifact
        nxpix: int64                 # number of pixels in x
        nypix: int64                 # number of pixels in y
        nzpix: int64                 # number of pixels in z
        nxpix_offset: int64          # number of offset pixels in x
        nxpix_retrace: int64         # number of retrace pixels in x
        pixel_size_um :float32                # width of a pixel in um (also height if y is second dimension)
        z_step_um = NULL :float32             # z-step in um
        """
        return definition

    @property
    def new_primary_keys(self) -> list:
        """Return the list of primary key names added by this table beyond the experiment table.

        Returns
        -------
        list
            List of primary key column names (e.g. ['field', 'region']).
        """
        new_primary_keys = ['field']
        if self.incl_region:
            new_primary_keys.append('region')
        if self.incl_cond1:
            new_primary_keys.append('cond1')
        if self.incl_cond2:
            new_primary_keys.append('cond2')
        if self.incl_cond3:
            new_primary_keys.append('cond3')
        return new_primary_keys

    @property
    def key_source(self):
        try:
            return self.experiment_table.proj() * self.raw_params_table.proj()
        except (AttributeError, TypeError):
            pass

    @property
    @abstractmethod
    def userinfo_table(self):
        pass

    @property
    @abstractmethod
    def raw_params_table(self):
        pass

    @property
    @abstractmethod
    def experiment_table(self):
        pass

    @property
    def region_table(self):
        """Optional (if incl_region): the Region table, the single origin of `region`. Field inserts the regions it
        finds. Without it, Field defines `region` itself (legacy), and tables with their own `region` (per-region
        RetinaOrientation or OpticDisk) cannot be joined with Field."""
        return None

    def _insert_regions(self, exp_key: dict, regions) -> None:
        """Insert the regions of an experiment into the Region table (if bound), skipping existing ones."""
        if not self.incl_region or self.region_table is None:
            return
        self.region_table().insert([dict(exp_key, region=region) for region in sorted(set(regions))],
                                   skip_duplicates=True, ignore_extra_fields=True)

    class StackAverages(dj.Part):
        @property
        def definition(self):
            definition = """
            # Stack median (over time of the available channels)
            -> master
            ch_name : varchar(32)  # name of the channel
            ---
            ch_average :<blob>  # Stack median over time
            """
            return definition

    def load_exp_file_info_df(
            self,
            exp_key: dict,
            filter_kind: str | list | None = 'response',
            with_field_only: bool = True,
            from_raw_data: bool | None = None,
    ) -> pd.DataFrame:
        """Load file info dataframe for a given experiment key.

        Parameters
        ----------
        exp_key : dict
            Primary key identifying the experiment.
        filter_kind : str or list or None, optional
            File kind(s) to keep (e.g. 'response', 'hr'). Default is 'response'.
        with_field_only : bool, optional
            If True, drop rows without a field identifier. Default is True.
        from_raw_data : bool | None, optional
            Whether to load from raw data directory. If None, read from
            `raw_params_table`. Default is None.

        Returns
        -------
        pd.DataFrame
            DataFrame with one row per file, containing columns such as
            'filepath', 'field', 'kind', 'stimulus', 'region', etc.
        """
        if from_raw_data is None:
            from_raw_data = (self.raw_params_table & exp_key).fetch1('from_raw_data')
        header_path = (self.experiment_table & exp_key).fetch1('header_path')
        data_folder = (self.userinfo_table & exp_key).fetch1("raw_data_dir" if from_raw_data else "pre_data_dir")
        user_dict = (self.userinfo_table & exp_key).fetch1()

        if os.path.isdir(os.path.join(header_path, data_folder)):
            file_info_df = get_file_info_df(os.path.join(header_path, data_folder), user_dict, from_raw_data)
        else:
            warnings.warn(f"Data folder {data_folder} not found for key {exp_key}")
            return pd.DataFrame()

        if with_field_only and len(file_info_df) > 0:
            file_info_df = file_info_df[file_info_df['field'].notnull()]

        if self.lower_case_conds and len(file_info_df) > 0:
            file_info_df = lower_case_cond_columns(file_info_df)

        if len(file_info_df) > 0:
            if filter_kind is not None:
                if isinstance(filter_kind, str):
                    filter_kind = [filter_kind]
                file_info_df = file_info_df[file_info_df['kind'].isin(filter_kind)]

            file_info_df = file_info_df.sort_values('mask_order', ascending=True)

            # Set defaults (a condition column is missing if its location in UserInfo is NULL)
            if self.incl_region and 'region' not in file_info_df:
                raise ValueError(f"incl_region is set, but UserInfo.region_loc is NULL for {exp_key}: "
                                 f"set region_loc or incl_region = False")
            for name, default in dict(cond1='control', cond2='control', cond3='control', region='N/A').items():
                if getattr(self, f'incl_{name}'):
                    file_info_df[name] = file_info_df[name].fillna(default) if name in file_info_df else default

        return file_info_df

    def make(self, key: dict, verboselvl: int = 0) -> None:
        """Populate field entries for the given experiment key.

        Scans for data files on the filesystem and inserts field records
        along with associated stack averages.

        Parameters
        ----------
        key : dict
            The primary key identifying the experiment to process.
        verboselvl : int, optional
            Verbosity level (0 = silent). Default is 0.
        """
        self._add_entries(
            key, only_new=False, verboselvl=verboselvl, suppress_errors=False, restr_headers=None,
            allow_user_input=False)

    def rescan_filesystem(self, restrictions: dict = None, verboselvl: int = 0, suppress_errors: bool = False,
                          allow_user_input: bool = False, restr_headers: Optional[list] = None) -> None:
        """Scan filesystem for new fields and add them to the database.

        Parameters
        ----------
        restrictions : dict, optional
            Restriction applied to the key source before scanning.
            Default is None (no restriction).
        verboselvl : int, optional
            Verbosity level (0 = silent). Default is 0.
        suppress_errors : bool, optional
            If True, print errors instead of raising. Default is False.
        allow_user_input : bool, optional
            If True, prompt user when a file fails to load (needs an interactive session). Default is False.
        restr_headers : list | None, optional
            If provided, only process header paths in this list. Default is None.
        """
        if restrictions is None:
            restrictions = dict()

        for key in (self.key_source & restrictions):
            self._add_entries(
                key, restr_headers=restr_headers, only_new=True, verboselvl=verboselvl, suppress_errors=suppress_errors,
                allow_user_input=allow_user_input)

    def _add_entries(
            self,
            exp_key: dict,
            only_new: bool,
            verboselvl: int,
            suppress_errors: bool,
            allow_user_input: bool = False,
            restr_headers: Optional[list] = None,
    ) -> None:
        """Add all fields for a given Experiment.

        Parameters
        ----------
        exp_key : dict
            Primary key of the experiment to process.
        only_new : bool
            If True, skip fields that already exist in the database.
        verboselvl : int
            Verbosity level (0 = silent).
        suppress_errors : bool
            If True, print errors instead of raising.
        allow_user_input : bool, optional
            If True, prompt user when a file fails to load. Default is False.
        restr_headers : list | None, optional
            If provided, only process header paths in this list. Default is None.
        """
        if verboselvl > 5:
            print(f"add_experiment_fields for key =\n{exp_key}")

        if restr_headers is not None:
            header_path = (self.experiment_table & exp_key).fetch1('header_path')
            if header_path not in restr_headers:
                if verboselvl > 1:
                    print(f"\tSkipping header_path `{header_path}` because of restriction")
                return

        file_info_df = self.load_exp_file_info_df(exp_key)
        if len(file_info_df) == 0:
            if verboselvl > 0:
                print(f"\tSkipping because no files found for key={exp_key}")
            return

        if self.incl_region:
            self._insert_regions(exp_key, file_info_df['region'])

        if len(self.new_primary_keys) > 0:
            field_dfs = file_info_df.groupby(self.new_primary_keys)
        else:
            field_dfs = [(None, file_info_df)]

        if verboselvl > 0:
            print(f"Found {len(file_info_df)} files in {len(field_dfs)} fields for key={exp_key}")

        for i, (field_info, field_df) in enumerate(field_dfs):

            if verboselvl > 5:
                print(f"Checking field: {field_info} ({i + 1}/{len(field_dfs)})")

            if len(self.new_primary_keys) > 0:
                field_key = {**dict(zip(self.new_primary_keys, field_info)), **exp_key}
            else:
                field_key = exp_key

            if verboselvl > 5:
                print(f"checking field: {field_key}")

            if only_new and (len((self & field_key).proj()) > 0):
                if verboselvl > 1:
                    print(f"\tSkipping field `{field_key}` because it already exists")
                continue

            if verboselvl > 0:
                print(f"\tAdding field: `{field_key}`")

            try:
                self._add_entry(field_key=field_key, filepaths=field_df['filepath'].values,
                                allow_user_input=allow_user_input, verboselvl=verboselvl)
            except NoReadableFileError as e:  # Skip only this field, add the other fields of the experiment
                warnings.warn(f"Skipping field {field_key}: {e}")
            except Exception as e:
                if suppress_errors:
                    print("Suppressed Error:", e, '\n\tfor key:\n', field_key, '\n\t', field_df['filepath'])
                else:
                    raise e

    def _add_entry(
            self,
            field_key: dict,
            filepaths: np.ndarray,
            verboselvl: int = 0,
            allow_user_input: bool = False,
    ) -> None:
        """Add a single field entry to the database.

        Loads the first readable file from `filepaths`, extracts scan
        metadata, and inserts the field and stack-average records.

        Parameters
        ----------
        field_key : dict
            Primary key for the field entry.
        filepaths : np.ndarray
            Ordered list/array of candidate file paths to try loading.
        verboselvl : int, optional
            Verbosity level (0 = silent). Default is 0.
        allow_user_input : bool, optional
            If True, prompt user when a file fails to load. Default is False.
        """
        if verboselvl > 4:
            print('\t\tAdd field with files:', filepaths)

        setup_kwargs = self.recording_setup_kwargs(field_key)

        rec = self._load_first_file_wo_error(
            filepaths=filepaths, setupid=setup_kwargs.pop('setup_id'), date=setup_kwargs.pop('date'),
            allow_user_input=allow_user_input, **setup_kwargs)
        field_entry, avg_entries = self.complete_keys(base_key=field_key, rec=rec)

        self.insert1(field_entry, allow_direct_insert=True)
        for avg_entry in avg_entries:
            self.StackAverages().insert1(avg_entry, allow_direct_insert=True)

    @staticmethod
    def _load_first_file_wo_error(
            filepaths: np.ndarray,
            setupid: str,
            date,
            allow_user_input: bool = False,
            **setup_kwargs,
    ) -> ScanMRecording:
        """Load the first file from `filepaths` that can be read without error.

        Parameters
        ----------
        filepaths : np.ndarray
            Ordered list/array of candidate file paths to try.
        setupid : str
            Setup identifier forwarded to `ScanMRecording`.
        date : datetime.date
            Recording date forwarded to `ScanMRecording`.
        allow_user_input : bool, optional
            If True, prompt user to continue after a load failure. Default is False.
        **setup_kwargs
            Further setup parameters for `ScanMRecording` (stimulator_delay, scan_width_um, npixartifact).

        Returns
        -------
        ScanMRecording
            Successfully loaded recording object.

        Raises
        ------
        NoReadableFileError
            If no file can be loaded.
        OSError
            If the user declines to try the next file (`allow_user_input`).
        """
        errors = []
        for i, filepath in enumerate(filepaths):
            try:
                return ScanMRecording(filepath=filepath, setup_id=setupid, date=date, **setup_kwargs)
            except Exception as e:
                error_msg = f"Failed to load file with error {e}:\n{filepath}"
                errors.append(error_msg)
                if i == len(filepaths) - 1:
                    break
                if allow_user_input:
                    if input(f"{error_msg}\nTry {filepaths[i + 1]} instead? (y/n)") != 'y':
                        raise OSError(error_msg)
                else:
                    warnings.warn(f"{error_msg}\nTrying {filepaths[i + 1]} instead.")
        raise NoReadableFileError("None of the files can be loaded:\n" + "\n".join(errors))

    def complete_keys(self, base_key: dict, rec: ScanMRecording) -> tuple[dict, list]:
        """Build the field entry dict and stack-average entry dicts from a recording.

        Parameters
        ----------
        base_key : dict
            Primary key dict to extend with scan metadata.
        rec : ScanMRecording
            Loaded recording object providing scan parameters and channel stacks.

        Returns
        -------
        tuple[dict, list]
            field_entry : dict
                Complete entry dict ready for insertion into the Field table.
            avg_entries : list of dict
                List of entry dicts for insertion into the StackAverages part table.
        """
        field_entry = deepcopy(base_key)

        field_entry["field_data_file"] = relative_store_path(rec.filepath, self._filepath_store)
        field_entry["absx"] = rec.pos_x_um
        field_entry["absy"] = rec.pos_y_um
        field_entry["absz"] = rec.pos_z_um
        field_entry["scan_type"] = rec.scan_type
        field_entry["npixartifact"] = rec.pix_n_artifact
        field_entry["nxpix"] = rec.pix_nx
        field_entry["nypix"] = rec.pix_ny
        field_entry["nzpix"] = rec.pix_nz
        field_entry["nxpix_offset"] = rec.pix_n_line_offset
        field_entry["nxpix_retrace"] = rec.pix_n_retrace
        field_entry["pixel_size_um"] = rec.pix_dx_um
        field_entry["z_step_um"] = rec.pix_dz_um

        # get stack avgs
        avg_entries = []
        for name, stack in rec.ch_stacks.items():
            avg_entry = deepcopy(base_key)
            avg_entry["ch_name"] = name
            avg_entry["ch_average"] = np.nanmedian(stack, 2).astype(np.float32)
            avg_entries.append(avg_entry)

        return field_entry, avg_entries

    def plot1(self, key: dict | None = None, gamma: float = 0.7) -> None:
        """Plot main and alternative channel stack averages for a single field.

        Parameters
        ----------
        key : dict | None, optional
            Primary key identifying the field to plot. If None, the first
            available key is used.
        gamma : float, optional
            Gamma correction exponent applied to the image. Default is 0.7.
        """
        key = get_primary_key(table=self, key=key)
        data_name, alt_name = self.userinfo_table().get_stack_names(key)
        main_ch_average = load_array((self.StackAverages & key & dict(ch_name=data_name)).fetch1('ch_average'))
        try:
            alt_ch_average = load_array(
                (self.StackAverages & key & dict(ch_name=alt_name)).fetch1('ch_average'))
        except dj.DataJointError:
            alt_ch_average = np.full_like(main_ch_average, np.nan)

        npixartifact, scan_type = (self & key).fetch1('npixartifact', 'scan_type')
        plot_field(main_ch_average, alt_ch_average, scan_type=scan_type,
                   title=key, npixartifact=npixartifact, figsize=(8, 4), gamma=gamma)
