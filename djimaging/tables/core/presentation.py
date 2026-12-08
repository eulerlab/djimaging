from __future__ import annotations

import warnings
from abc import abstractmethod
from copy import deepcopy

import datajoint as dj
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from djimaging.utils.dj_storage import load_array, local_path, relative_store_path
from djimaging.utils.dj_utils import get_primary_key
from djimaging.utils.plot_utils import plot_field
from djimaging.utils.scanm.recording import ScanMRecording
from djimaging.utils.stimulus_listing import is_listed_for
from djimaging.tables.core.setup_params import RecordingSetupMixin


def check_listed_for_presentation(file_info: dict, stim_name: str, alias: str) -> None:
    """Raise a ValueError if the recording described by `file_info` (a row of the file info DataFrame, with
    'stimulus', 'kind' and 'filepath') is not listed for stimulus `stim_name`. Last check before a Presentation
    is inserted, see djimaging.utils.stimulus_listing."""
    if not is_listed_for(file_info.get('stimulus'), stim_name, alias, kind=file_info.get('kind', 'response')):
        raise ValueError(f"Recording {file_info.get('filepath')} with stimulus `{file_info.get('stimulus')}` is not "
                         f"listed for stimulus `{stim_name}` (aliases: {alias}). Not added to Presentation.")


class PresentationTemplate(RecordingSetupMixin, dj.Computed):
    database = ""
    _filepath_store = "reference"
    incl_region = True  # Include region as primary key?
    incl_cond1 = True  # Include condition 1 as primary key?
    incl_cond2 = False  # Include condition 2 as primary key?
    incl_cond3 = False  # Include condition 3 as primary key?

    @property
    def definition(self):
        definition = f"""
        # information about each stimulus presentation
        -> self.field_table
        -> self.stimulus_table
        -> self.raw_params_table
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
        pres_data_file :<filepath@{self._filepath_store}>  # source acquisition file (e.g. HDF5)
        triggertimes :<blob>              # triggertimes in each presentation
        trigger_valid :bool     # Are triggers as expected (1) or not (0)?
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
        new_primary_keys = ['stim_name']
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
    @abstractmethod
    def raw_params_table(self) -> dj.Table:
        """Return the raw data parameters lookup table."""
        pass

    @property
    @abstractmethod
    def field_table(self) -> dj.Table:
        """Return the field table."""
        pass

    @property
    @abstractmethod
    def stimulus_table(self) -> dj.Table:
        """Return the stimulus table."""
        pass

    @property
    @abstractmethod
    def experiment_table(self) -> dj.Table:
        """Return the experiment table."""
        pass

    @property
    @abstractmethod
    def userinfo_table(self) -> dj.Table:
        """Return the user info table."""
        pass

    @property
    def key_source(self):
        """Return the key source for this computed table."""
        try:
            return self.field_table.proj() * self.stimulus_table.proj() * self.raw_params_table.proj()
        except (AttributeError, TypeError):
            pass

    class StackAverages(dj.Part):
        @property
        def definition(self):
            definition = """
            # Stack median (over time of the available channels)
            -> master
            ch_name : varchar(32)  # name of the channel
            ---
            ch_average : <blob>  # Stack median over time
            """
            return definition

    class ScanInfo(dj.Part):
        @property
        def definition(self):
            definition = """
            # Data read from wParamsNum and wParamsStr tables in h5 file
            -> master
            ---
            scan_frequency=-1 :float32             # Scanning frequency in Hz
            scan_period=-1 :float32                # Scanning duration per frame in seconds
            line_duration=-1 :float32              # Line duration from OS_Parameters
            real_pixel_duration=-1 :float32        # Duration of a pixel (un-cropped)
            zoom :float32                          # Zoom of objective, changes pixel size
            angle_deg :float32                     # Angle of objective, changes rotation of image
            scan_params_dict :<blob>           # Other ScanM parameters less frequently used
            """
            return definition

    def load_field_stim_file_info_df(self, field_stim_key: dict):
        """Load file info for a given field-stimulus key into a DataFrame.

        Args:
            field_stim_key: Primary key dict identifying a field and stimulus
                combination.

        Returns:
            A pandas DataFrame with one row per matching response file,
            including columns for filepath, stimulus name, and any condition
            columns required by the presentation table's primary-key schema.
        """
        file_info_df = self.field_table().load_exp_file_info_df(field_stim_key, filter_kind='response')
        if len(file_info_df) == 0:  # e.g. data folder not found: a DataFrame without columns
            file_info_df = pd.DataFrame(columns=['filepath', 'stimulus', 'kind', *self.field_table().new_primary_keys])

        for new_key in self.field_table().new_primary_keys:
            file_info_df = file_info_df[file_info_df[new_key] == field_stim_key[new_key]]

        # Keep only recordings listed for this stimulus (the "listed" rule, see djimaging.utils.stimulus_listing)
        alias = (self.stimulus_table & field_stim_key).fetch1('alias')
        if len(file_info_df) > 0:
            file_info_df = file_info_df[[
                is_listed_for(stim, field_stim_key['stim_name'], alias, kind=kind)
                for stim, kind in zip(file_info_df['stimulus'], file_info_df['kind'])]].copy()
        file_info_df['stim_name'] = field_stim_key['stim_name']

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
        """Populate all presentation entries for the given key.

        Args:
            key: Primary key dict identifying a field-stimulus combination to
                populate.
            verboselvl: Verbosity level controlling diagnostic output.
        """
        self._add_entries(key, only_new=False, verboselvl=verboselvl, suppress_errors=False)

    def rescan_filesystem(
            self,
            restrictions: dict = None,
            verboselvl: int = 0,
            suppress_errors: bool = False,
    ) -> None:
        """Scan filesystem for new presentations and add them to the database.

        Args:
            restrictions: Optional restriction dict applied to the key source
                before scanning. Defaults to no restriction.
            verboselvl: Verbosity level controlling diagnostic output.
            suppress_errors: If True, print errors instead of raising them.
        """
        if restrictions is None:
            restrictions = dict()

        for key in (self.key_source & restrictions):
            self._add_entries(key, only_new=True, verboselvl=verboselvl, suppress_errors=suppress_errors)

    def _add_entries(
            self,
            field_stim_key: dict,
            only_new: bool,
            verboselvl: int,
            suppress_errors: bool,
    ) -> None:
        """Add entries for a given Field + Stimulus combination.

        This can result in multiple presentations when different conditions
        (e.g. region, cond1) are present in the file-info DataFrame.

        Args:
            field_stim_key: Primary key dict identifying a field-stimulus
                combination.
            only_new: If True, skip keys that already exist in the table.
            verboselvl: Verbosity level controlling diagnostic output.
            suppress_errors: If True, print errors instead of raising them.
        """
        if verboselvl > 2:
            print('\nProcessing key:', field_stim_key)

        file_info_df = self.load_field_stim_file_info_df(field_stim_key)

        if len(self.new_primary_keys) > 0:
            pres_dfs = file_info_df.groupby(self.new_primary_keys)
        else:
            pres_dfs = [(None, file_info_df)]

        if (verboselvl > 0 and len(file_info_df) > 0) or verboselvl > 3:
            print(f"Found {len(file_info_df)} files for key={field_stim_key}")

        if verboselvl > 3:
            print(file_info_df['filepath'].values)

        for pres_info, pres_df in pres_dfs:
            if len(self.new_primary_keys) > 0:
                pres_key = {**dict(zip(self.new_primary_keys, pres_info)), **field_stim_key}
            else:
                pres_key = field_stim_key

            if len(pres_df) > 1:
                raise ValueError(f"Found multiple files for key={pres_key}:\n{pres_df['filepath'].values}\n"
                                 "Probably you have multiple conditions / regions for the same field. "
                                 "Please check the primary keys of the field and presentation table. "
                                 "Consider setting `incl_region=True`, `incl_cond1=True` etc.")

            if only_new and (len((self & pres_key).proj()) > 0):
                if verboselvl > 1:
                    print(f"\tSkipping presentation `{pres_key}` because it already exists")
                continue

            # Gate: never insert a recording that is not listed for this stimulus
            check_listed_for_presentation(pres_df.iloc[0], pres_key['stim_name'],
                                          (self.stimulus_table & pres_key).fetch1('alias'))

            if verboselvl > 0:
                print(f"\tAdding presentation: `{pres_key}`")

            try:
                self._add_entry(
                    pres_key=pres_key, filepath=pres_df.iloc[0]['filepath'], verboselvl=verboselvl)
            except Exception as e:
                if suppress_errors:
                    print("Suppressed Error:", e, '\n\tfor key:\n', pres_key, '\n\t', pres_df.iloc[0]['filepath'])
                else:
                    raise e

    def _add_entry(self, pres_key: dict, filepath: str, verboselvl: int = 0) -> None:
        """Add a single presentation entry for a Field + Stimulus + Conditions combination.

        Args:
            pres_key: Primary key dict identifying this specific presentation,
                including any condition columns.
            filepath: Absolute path to the ScanM recording file for this
                presentation.
            verboselvl: Verbosity level controlling diagnostic output.
        """

        if verboselvl > 4:
            print('\t\tAdd presentation with file:', filepath)

        setup_kwargs = self.recording_setup_kwargs(pres_key)
        from_raw_data, trigger_precision, compute_from_stack = (self.raw_params_table & pres_key).fetch1(
            'from_raw_data', 'trigger_precision', 'compute_from_stack')
        isrepeated, ntrigger_rep, stim_dict = (self.stimulus_table & pres_key).fetch1(
            "isrepeated", "ntrigger_rep", "stim_dict")

        rec = ScanMRecording(filepath=filepath, **setup_kwargs,
                             repeated_stim=isrepeated, ntrigger_rep=ntrigger_rep, time_precision=trigger_precision)

        if compute_from_stack or from_raw_data:
            # Non-repeated stimulus with versions of different length: expect at least the shortest one
            ntrigger_min = min((stim_dict or {}).get('ntrigger_versions') or [ntrigger_rep])
            min_expected_triggers = 2 * ntrigger_rep if isrepeated else int(0.8 * ntrigger_min)
            compute_triggers_with_retry(rec, min_expected_triggers=min_expected_triggers, verboselvl=verboselvl)

        pres_entry, scaninfo_entry, avg_entries = self._complete_keys(pres_key, rec)

        # Sanity checks
        field_pixel_size_um = (self.field_table & pres_key).fetch1("pixel_size_um")
        if not np.isclose(pres_entry['pixel_size_um'], field_pixel_size_um):
            warnings.warn(
                f"Warning for key={pres_key}.\n"
                f"pixel_size_um {pres_entry['pixel_size_um']:.3g} is different in field {field_pixel_size_um}. "
                f"Did you use a different zoom? This can result in unexpected problems.")

        if pres_entry["trigger_valid"] == 0:
            warnings.warn(
                f"Warning for key={pres_key}.\n"
                f'Found {pres_entry["triggertimes"].size} triggers, expected {ntrigger_rep} '
                f'{"(per rep)" if isrepeated else ""}: {filepath}.')

        self.insert1(pres_entry, allow_direct_insert=True)
        self.ScanInfo().insert1(scaninfo_entry, allow_direct_insert=True)
        for avg_entry in avg_entries:
            self.StackAverages().insert1(avg_entry, allow_direct_insert=True)

    def _complete_keys(self, base_key: dict, rec: "ScanMRecording") -> tuple[dict, dict, list]:
        """Build the three entry dicts needed to insert a presentation record.

        Args:
            base_key: Primary key dict for the presentation.
            rec: A fully-loaded ScanMRecording instance for this presentation.

        Returns:
            A 3-tuple of (pres_entry, scaninfo_entry, avg_entries) where
            pres_entry is the main presentation row, scaninfo_entry is the
            ScanInfo part-table row, and avg_entries is a list of StackAverages
            part-table rows (one per channel).
        """
        pres_entry = deepcopy(base_key)
        pres_entry["pres_data_file"] = relative_store_path(rec.filepath, self._filepath_store)

        pres_entry["trigger_valid"] = int(rec.trigger_valid)
        pres_entry["triggertimes"] = rec.trigger_times.astype(np.float32)

        pres_entry["absx"] = rec.pos_x_um
        pres_entry["absy"] = rec.pos_y_um
        pres_entry["absz"] = rec.pos_z_um
        pres_entry["scan_type"] = rec.scan_type
        pres_entry["npixartifact"] = rec.pix_n_artifact
        pres_entry["nxpix"] = rec.pix_nx
        pres_entry["nypix"] = rec.pix_ny
        pres_entry["nzpix"] = rec.pix_nz
        pres_entry["nxpix_offset"] = rec.pix_n_line_offset
        pres_entry["nxpix_retrace"] = rec.pix_n_retrace
        pres_entry["pixel_size_um"] = rec.pix_dx_um
        pres_entry["z_step_um"] = rec.pix_dz_um
        pres_entry["nframes"] = rec.ch_n_frames

        # get stack avgs
        avg_entries = []
        for name, stack in rec.ch_stacks.items():
            avg_entry = deepcopy(base_key)
            avg_entry["ch_name"] = name
            avg_entry["ch_average"] = np.nanmedian(stack, 2).astype(np.float32)
            avg_entries.append(avg_entry)

        # extract params for scaninfo
        scaninfo_entry = deepcopy(base_key)

        scaninfo_entry["scan_frequency"] = rec.scan_frequency
        scaninfo_entry["scan_period"] = rec.scan_period
        scaninfo_entry["line_duration"] = rec.scan_line_duration
        scaninfo_entry["real_pixel_duration"] = rec.real_pixel_duration
        scaninfo_entry["zoom"] = rec.obj_zoom
        scaninfo_entry["angle_deg"] = rec.obj_angle_deg
        scaninfo_entry["scan_params_dict"] = rec.wparams_other

        return pres_entry, scaninfo_entry, avg_entries

    def check_triggers(self, *restrictions, only_broken: bool = True, **check_kwargs):
        """Detect broken triggers (read-only): wrong count, duplicates, triggers outside the recording, irregular
        repetitions or a timing that differs from the other presentations of the stimulus.

        See :mod:`djimaging.utils.trigger_checks` for the issue codes and ``check_kwargs`` (tolerances, e.g.
        ``count_rel_tol``). Non-repeated stimuli with versions of different length declare their accepted trigger
        counts in ``Stimulus.stim_dict['ntrigger_versions']``.

        Args:
            *restrictions: Restrictions of the presentations to check.
            only_broken: Return only presentations with issues.

        Returns:
            A DataFrame with one row per presentation: key, ``n_triggers``, ``issues`` and ``details``.
        """
        from djimaging.utils.trigger_checks import check_triggers_of_presentations

        restricted = self
        for restriction in restrictions:  # combined with AND, as in populate
            restricted = restricted & restriction

        rel = self * self.ScanInfo().proj('scan_period') * self.stimulus_table().proj('ntrigger_rep', 'isrepeated')
        rows = (rel & restricted.proj()).proj('triggertimes', 'nframes', 'scan_period', 'ntrigger_rep',
                                       'isrepeated').to_dicts()
        # The typical timing of a stimulus comes from all its presentations, not only the restricted ones
        stim_names = sorted({row['stim_name'] for row in rows})
        reference_rows = (rel & [dict(stim_name=s) for s in stim_names]).proj(
            'triggertimes', 'ntrigger_rep', 'isrepeated').to_dicts() if stim_names else []
        # Accepted trigger counts of non-repeated stimuli with versions of different length
        versions = {s['stim_name']: (s['stim_dict'] or {}).get('ntrigger_versions') for s in (
            self.stimulus_table() & [dict(stim_name=s) for s in stim_names]).proj('stim_dict').to_dicts()} \
            if stim_names else {}
        for row in [*rows, *reference_rows]:
            row['triggertimes'] = load_array(row['triggertimes'])
            row['ntrigger_versions'] = versions.get(row['stim_name'])

        return check_triggers_of_presentations(rows, key_names=list(self.primary_key), only_broken=only_broken,
                                               reference_rows=reference_rows, **check_kwargs)

    def plot1(self, key: dict = None, gamma: float = 0.7) -> None:
        """Plot the main and alternative channel stack averages for one presentation.

        Args:
            key: Primary key identifying the presentation to plot. If None,
                the first available key is used.
            gamma: Gamma correction value for display. Default is 0.7.
        """
        key = get_primary_key(table=self, key=key)
        npixartifact, scan_type = (self.field_table & key).fetch1('npixartifact', 'scan_type')
        data_name, alt_name = self.userinfo_table().get_stack_names(key)
        main_ch_average = load_array((self.StackAverages & key & dict(ch_name=data_name)).fetch1('ch_average'))
        try:
            alt_ch_average = load_array(
                (self.StackAverages & key & dict(ch_name=alt_name)).fetch1('ch_average'))
        except dj.DataJointError:
            alt_ch_average = np.full_like(main_ch_average, np.nan)
        plot_field(main_ch_average, alt_ch_average, scan_type=scan_type,
                   title=key, npixartifact=npixartifact, figsize=(8, 4), gamma=gamma)

    def plot1_triggers(self, key: dict = None) -> tuple:
        """Plot the trigger trace and detected trigger times for one presentation.

        Args:
            key: Primary key identifying the presentation to plot. If None,
                the first available key is used.

        Returns:
            A 3-tuple of (fig, ax, rec) where fig and ax are the matplotlib
            Figure and Axes, and rec is the loaded ScanMRecording instance.
        """
        key = get_primary_key(table=self, key=key)
        triggertimes, filepath = (self & key).fetch1('triggertimes', 'pres_data_file')
        triggertimes = load_array(triggertimes)

        setup_kwargs = self.recording_setup_kwargs(key)
        isrepeated, ntrigger_rep = (self.stimulus_table & key).fetch1("isrepeated", "ntrigger_rep")

        with local_path(filepath, self._filepath_store) as filepath_local:
            rec = ScanMRecording(filepath=filepath_local, **setup_kwargs,
                                 repeated_stim=isrepeated, ntrigger_rep=ntrigger_rep)
            rec.set_auto_trigger_threshold()
            trigger_trace = rec.ch_stacks[rec.trigger_ch_name].T.flatten()

        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        ax.set_title(f"{len(triggertimes)} triggers detected")
        ax.plot(np.arange(trigger_trace.size) * (rec.scan_line_duration / rec.pix_nx),
                trigger_trace)
        if np.isfinite(rec.trigger_threshold):  # inf for a flat trigger channel
            ax.axhline(rec.trigger_threshold, c='r')
            ax.plot(triggertimes, np.full(len(triggertimes), rec.trigger_threshold), 'ro')
        return fig, ax, rec


def compute_triggers_with_retry(rec: ScanMRecording, min_expected_triggers: int, n_retries: int = 5,
                                factor: float = 0.8, verboselvl: int = 0) -> None:
    """Compute the triggers of `rec` with the auto threshold, lowering it if too few triggers are found.

    The threshold is multiplied by `factor` up to `n_retries` times until at least `min_expected_triggers` are found.
    If that never happens, the auto threshold is restored and a warning is issued. A flat trigger channel (auto
    threshold ``inf``) has no pulses to find and is not retried.
    """
    rec.compute_triggers(trigger_threshold='auto')
    original_threshold = rec.trigger_threshold
    n_found = rec.trigger_times.size

    i = 0
    while n_found < min_expected_triggers and i < n_retries and np.isfinite(rec.trigger_threshold):
        if verboselvl > 1:
            print(f"Found {n_found} triggers, expected at least {min_expected_triggers}. "
                  f"Reducing the trigger threshold for {rec.filepath}")
        rec.trigger_threshold = factor * rec.trigger_threshold
        rec.compute_triggers()
        n_found = rec.trigger_times.size
        i += 1

    if n_found < min_expected_triggers:
        if i > 0:
            rec.compute_triggers(trigger_threshold=original_threshold)
            n_found = rec.trigger_times.size
        warnings.warn(f"Found {n_found} triggers, expected at least {min_expected_triggers}"
                      f"{' (also with a reduced trigger threshold)' if i > 0 else ''}: {rec.filepath}")
    elif i > 0 and verboselvl > 0:
        print(f"Reduced trigger threshold to {rec.trigger_threshold:.3g} for {rec.filepath}")
