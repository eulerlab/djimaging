from __future__ import annotations

import warnings
from collections.abc import Iterable
from pathlib import Path

import datajoint as dj
import numpy as np

from djimaging.utils.dj_storage import relative_store_path

# Per-repetition snippet baseline (median of the first frames of each snippet) of Baden et al. 2016 / Franke et al. 2017:
# 8 frames for the chirp and 5 frames for the moving bar at 7.8125 Hz (0.128 s per frame).
CHIRP_SNIPPET_BASE_DT = 8 * 0.128
MOVINGBAR_SNIPPET_BASE_DT = 5 * 0.128
# Moving bar snippets of Baden et al. 2016 start 4 frames after the trigger. The RGC classifier was trained on the
# moving bar time component (first 32 frames) of snippets cut this way.
MOVINGBAR_TRIGGER_DELAY = 4 * 0.128


def log_identifiers(stim_hash_list=None, stim_name_list=None) -> dict:
    """`stim_dict` entries that identify a stimulus in the QDSpy logs (used by `PresentationLog`).

    stim_hash_list: md5 hashes of the QDSpy stimulus scripts, stim_name_list: QDSpy stimulus file names (without
    extension). Both as written in the QDSpy log files.
    """
    out = {}
    for k, v in (('stim_hash_list', stim_hash_list), ('stim_name_list', stim_name_list)):
        if v is not None:
            if isinstance(v, str):
                raise TypeError(f"{k} must be a list of strings, not a string.")
            out[k] = [str(x) for x in v]
    return out


def check_trial_info(trial_info: list, ntrigger_rep: int) -> list:
    """Validate canonical trial dictionaries and their trigger counts.

    ``ntrigger_rep == 1`` denotes one snippet per trial, as used for moving
    bars. Otherwise the trial sequence must contain ``ntrigger_rep`` triggers.
    """
    if not isinstance(trial_info, (list, np.ndarray)) or len(trial_info) == 0:
        raise TypeError('trial_info must be a nonempty list of dictionaries')

    checked = []
    for trial in trial_info:
        if not isinstance(trial, dict):
            raise TypeError("Each trial must be a dictionary with 'name' and 'ntrigger' keys")
        if not {'name', 'ntrigger'} <= trial.keys():
            raise ValueError("Each trial must define 'name' and 'ntrigger'")
        trial = dict(trial)
        for key, value in trial.items():
            if key not in ('name', 'ntrigger', 'ntrigger_split'):
                raise ValueError(f'Unknown trial_info key: {key}')
            if key in ('ntrigger', 'ntrigger_split'):
                if int(value) != value or value < 1:
                    raise ValueError(f'{key} must be a positive integer, got {value}')
                trial[key] = int(value)  # used as trigger indices downstream
        checked.append(trial)

    ntrigger_total = sum(trial['ntrigger'] for trial in checked)
    if ntrigger_rep != 1 and ntrigger_total != ntrigger_rep:
        raise ValueError(f'Number of triggers in trial_info={ntrigger_total} must match ntrigger_rep={ntrigger_rep}.')
    return checked


class StimulusTemplate(dj.Manual):
    database = ""
    _filepath_store = "reference"

    @property
    def definition(self):
        definition = f"""
        # Light stimuli
        stim_name           :varchar(32)       # Unique string identifier
        ---
        alias               :varchar(999)       # Strings (_ seperator) to identify this stimulus, not case sensitive!
        stim_family=""      :varchar(191)       # To group stimuli (e.g. gChirp and lChirp) for downstream processing 
        framerate=0         :float32              # framerate in Hz
        isrepeated=0        :bool   # Is the stimulus repeated? Used for snippets
        ntrigger_rep=0      :int32 # Number of triggers (per repetition)
        stim_path=NULL       :<filepath@{self._filepath_store}>  # optional source stimulus file
        commit_id=""        :varchar(191)       # Commit id corresponding to stimulus entry in GitHub repo
        stim_hash=""        :varchar(191)       # QDSpy hash
        snippet_base_dt=NULL :float32             # Time used for snippet baseline estimation
        trial_info=NULL     :<blob>           # trial information, e.g. directions of moving bar
        stim_trace=NULL     :<npy@processed>           # array of stimulus if available
        stim_dict=NULL      :<blob>           # stimulus information dictionary, contains e.g. spatial extent
        """

        return definition

    def check_alias(self, alias: str, stim_name: str) -> None:
        """Raise an error if any part of alias is already used by another stimulus.

        Args:
            alias: Underscore-separated alias string for the new stimulus.
            stim_name: Name of the stimulus being added (excluded from the
                duplicate check so re-inserting the same stimulus is allowed).

        Raises:
            AssertionError: If any individual alias token already exists in the
                table for a different stimulus.
        """
        existing_aliases = (self - [dict(stim_name=stim_name)]).to_arrays('alias')  # Skip duplicate comparison
        new_aliases = alias.lower().split('_')
        for existing_alias in existing_aliases:
            for existing_alias_i in existing_alias.lower().split('_'):
                assert existing_alias_i not in new_aliases, \
                    f'Found existing alias `{existing_alias_i}`. Set `unique_alias` to False to insert duplicate.'

    def add_stimulus(self, stim_name: str, alias: str, stim_family: str = "", framerate: float = 0,
                     isrepeated: bool = 0, ntrigger_rep: int = 0, snippet_base_dt: float = None,
                     stim_path: str | Path | None = None, commit_id: str = "",
                     trial_info: Iterable = None, stim_trace: np.ndarray = None, stim_dict: dict = None,
                     skip_duplicates: bool = False, unique_alias: bool = True) -> None:
        """
        Add stimulus to database
        :param stim_name: See table definition.
        :param alias: See table definition.
        :param stim_family: See table definition.
        :param framerate: See table definition.
        :param isrepeated: See table definition.
        :param ntrigger_rep: See table definition.
        :param snippet_base_dt: See table definition.
        :param stim_path: See table definition.
        :param commit_id: See table definition.
        :param trial_info: See table definition.
        :param stim_trace: See table definition.
        :param stim_dict: See table definition.
        :param skip_duplicates: Silently skip duplicates.
        :param unique_alias: Check if any of the aliases is already in use.
        """
        assert np.round(ntrigger_rep) == ntrigger_rep, 'Value needs to be an integer'
        assert np.round(isrepeated) == isrepeated, 'Value needs to be an integer'

        if unique_alias:
            self.check_alias(alias, stim_name=stim_name)

        if stim_dict is not None:
            missing_info = [k for k, v in stim_dict.items() if v is None]
            if len(missing_info) > 0:
                warnings.warn(f'Values for {missing_info} in `stim_dict` for stimulus `{stim_name}` are None. '
                              + 'This may cause problems downstream.')

        if trial_info is not None:
            # noinspection PyTypeChecker
            trial_info = check_trial_info(trial_info=trial_info, ntrigger_rep=ntrigger_rep)

        key = {
            "stim_name": stim_name,
            "alias": alias.lower(),
            "stim_family": stim_family,
            "ntrigger_rep": int(np.round(ntrigger_rep)),
            "isrepeated": int(np.round(isrepeated)),
            "framerate": framerate,
            "stim_path": (
                relative_store_path(stim_path, self._filepath_store)
                if stim_path not in (None, "") else None
            ),
            "commit_id": commit_id,
            "snippet_base_dt": snippet_base_dt,
            "trial_info": trial_info,
            "stim_trace": stim_trace,
            "stim_dict": stim_dict,
        }

        self.insert1(key, skip_duplicates=skip_duplicates)

    def add_nostim(self, alias: str = "nostim_none", skip_duplicates: bool = False) -> None:
        """Add a placeholder 'no stimulus' entry to the table.

        Args:
            alias: Underscore-separated alias string for the nostim entry.
                Default is 'nostim_none'.
            skip_duplicates: If True, silently skip if the entry already
                exists. Default is False.
        """
        self.add_stimulus(
            stim_name='nostim',
            alias=alias,
            framerate=0,
            skip_duplicates=skip_duplicates,
            unique_alias=True
        )

    def add_noise(
            self,
            stim_name: str = "noise",
            stim_family: str = 'noise',
            framerate: float = 5.,
            ntrigger_rep: int = 1500,
            isrepeated: bool = False,
            snippet_base_dt: float = None,
            alias: str = None,
            nframes_per_trigger: int = 1,
            stim_trace: np.ndarray = None,
            stim_path: str | Path | None = None,
            pix_n_x: int = None,
            pix_n_y: int = None,
            pix_scale_x_um: float = None,
            pix_scale_y_um: float = None,
            n_colors: int = None,
            locations_cats: list = None,
            offset_x_um: float = None,
            offset_y_um: float = None,
            array_to_screen: dict | None = None,
            stim_hash_list: list[str] | None = None,
            stim_name_list: list[str] | None = None,
            skip_duplicates: bool = False,
    ) -> None:
        """Add a dense noise stimulus entry to the table.

        Args:
            stim_name: Unique string identifier for this stimulus. Default is
                'noise'.
            stim_family: Stimulus family label. Default is 'noise'.
            framerate: Stimulus frame rate in Hz. Default is 5.
            ntrigger_rep: Number of triggers per repetition. Default is 1500.
            isrepeated: Whether the stimulus is repeated. Default is False.
            snippet_base_dt: Baseline window duration for snippet correction.
            alias: Custom alias string; auto-generated from pixel scale if None.
            nframes_per_trigger: Number of stimulus frames per trigger.
                Default is 1.
            stim_trace: Optional numerical stimulus trace array.
            stim_path: Optional source stimulus file in the configured reference store.
            pix_n_x: Number of stimulus pixels in x.
            pix_n_y: Number of stimulus pixels in y.
            pix_scale_x_um: Pixel scale in x (micrometers).
            pix_scale_y_um: Pixel scale in y (micrometers).
            n_colors: Number of colour channels in the stimulus.
            locations_cats: List of spatial location categories.
            offset_x_um: Stimulus offset in x (micrometers). If None, 0 is
                assumed and a warning is issued.
            offset_y_um: Stimulus offset in y (micrometers). If None, 0 is
                assumed and a warning is issued.
            array_to_screen: QDSpy screen axis of the stimulus array x (column) and y (row) axes, e.g.
                {'x': '+y', 'y': '+x'} for the standard dense noise (`NOISE_ARRAY_TO_SCREEN` in
                djimaging.utils.stimulator). Required to align RFs with ROIs (RfRoiOffset).
            stim_hash_list: md5 hashes of the QDSpy stimulus scripts of this stimulus, as in the QDSpy logs.
                Used by `PresentationLog` to match presentations with their log entries.
            stim_name_list: QDSpy stimulus file names (without extension) of this stimulus, as in the QDSpy logs.
                Fallback of `PresentationLog` if no hash matches.
            skip_duplicates: If True, silently skip duplicate entries.
                Default is False.
        """

        if alias is None:
            alias = f"dn_noise_dn{pix_scale_x_um}m_noise{pix_scale_x_um}m"

        stim_dict = {
            "nframes_per_trigger": nframes_per_trigger,
        }

        if n_colors is not None:
            stim_dict["n_colors"] = n_colors
        if pix_n_x is not None:
            stim_dict["pix_n_x"] = pix_n_x
        if pix_n_y is not None:
            stim_dict["pix_n_y"] = pix_n_y
        if pix_scale_x_um is not None:
            stim_dict["pix_scale_x_um"] = pix_scale_x_um
        if pix_scale_y_um is not None:
            stim_dict["pix_scale_y_um"] = pix_scale_y_um
        if locations_cats is not None:
            stim_dict["locations_cats"] = locations_cats
        if offset_x_um is not None:
            stim_dict["offset_x_um"] = offset_x_um
        else:
            warnings.warn(
                "Stimulus offset not set. Assuming 0 offset. "
                "This is incorrect for the standard dense noise stimulus.")
            stim_dict["offset_x_um"] = 0

        if offset_y_um is not None:
            stim_dict["offset_y_um"] = offset_y_um
        else:
            warnings.warn(
                "Stimulus offset not set. Assuming 0 offset. "
                "This is incorrect for the standard dense noise stimulus.")
            stim_dict["offset_y_um"] = 0

        if array_to_screen is not None:
            from djimaging.utils.stimulator import axes_to_matrix
            axes_to_matrix(array_to_screen['x'], array_to_screen['y'])  # validate
            stim_dict["array_to_screen"] = dict(array_to_screen)

        stim_dict.update(log_identifiers(stim_hash_list, stim_name_list))

        self.add_stimulus(
            stim_name=stim_name,
            stim_family=stim_family,
            alias=alias,
            ntrigger_rep=ntrigger_rep,
            isrepeated=isrepeated,
            snippet_base_dt=snippet_base_dt,
            framerate=framerate,
            skip_duplicates=skip_duplicates,
            unique_alias=True,
            stim_trace=stim_trace,
            stim_path=stim_path,
            stim_dict=stim_dict,
        )

    def add_chirp(
            self,
            stim_name: str = "chirp",
            stim_family: str = 'chirp',
            spatialextent: float = None,
            framerate: float = 60.,
            ntrigger_rep: int = 2,
            isrepeated: bool = True,
            snippet_base_dt: float | None = CHIRP_SNIPPET_BASE_DT,
            stim_trace: np.ndarray = None,
            stim_path: str | Path | None = None,
            alias: str = None,
            stim_hash_list: list[str] | None = None,
            stim_name_list: list[str] | None = None,
            skip_duplicates: bool = False,
    ) -> None:
        """Add a chirp stimulus entry to the table.

        Args:
            stim_name: Unique string identifier. Default is 'chirp'.
            stim_family: Stimulus family label. Default is 'chirp'.
            spatialextent: Spatial extent of the stimulus in micrometers.
            framerate: Stimulus frame rate in Hz. Default is 60 [Hz].
            ntrigger_rep: Number of triggers per repetition. Default is 2.
            isrepeated: Whether the stimulus is repeated. Default is True.
            snippet_base_dt: Baseline window (s) subtracted from each repetition (median), as in Baden et al. 2016.
                Default is 8 frames at 7.8125 Hz. None disables it.
            stim_trace: Optional numerical stimulus trace array.
            stim_path: Optional source stimulus file in the configured reference store.
            alias: Custom alias string; defaults to a standard chirp alias if
                None.
            stim_hash_list: md5 hashes of the QDSpy stimulus scripts of this stimulus, as in the QDSpy logs.
                Used by `PresentationLog` to match presentations with their log entries.
            stim_name_list: QDSpy stimulus file names (without extension) of this stimulus, as in the QDSpy logs.
                Fallback of `PresentationLog` if no hash matches.
            skip_duplicates: If True, silently skip duplicate entries.
                Default is False.
        """

        if alias is None:
            alias = "chirp_gchirp_globalchirp_lchirp_localchirp"

        stim_dict = {
            "spatialextent": spatialextent,
        }

        stim_dict.update(log_identifiers(stim_hash_list, stim_name_list))

        self.add_stimulus(
            stim_name=stim_name,
            stim_family=stim_family,
            alias=alias,
            isrepeated=isrepeated,
            ntrigger_rep=ntrigger_rep,
            snippet_base_dt=snippet_base_dt,
            framerate=framerate,
            skip_duplicates=skip_duplicates,
            unique_alias=True,
            stim_trace=stim_trace,
            stim_path=stim_path,
            stim_dict=stim_dict,
        )

    def add_movingbar(
            self,
            stim_name: str = "movingbar",
            stim_family: str = 'movingbar',
            ntrigger_rep: int = 1,
            isrepeated: bool = True,
            trial_info: list = None,
            framerate: float = 60.,
            snippet_base_dt: float | None = MOVINGBAR_SNIPPET_BASE_DT,
            trigger_delay: float | None = MOVINGBAR_TRIGGER_DELAY,
            bardx: float = None,
            bardy: float = None,
            velumsec: float = None,
            tmovedurs: float = None,
            stim_dict_other: dict = None,
            stim_path: str | Path | None = None,
            alias: str = None,
            stim_hash_list: list[str] | None = None,
            stim_name_list: list[str] | None = None,
            skip_duplicates: bool = False,
    ) -> None:
        """Add a moving bar stimulus entry to the table.

        Args:
            stim_name: Unique string identifier. Default is 'movingbar'.
            stim_family: Stimulus family label. Default is 'movingbar'.
            ntrigger_rep: Number of triggers per repetition. Default is 1.
            isrepeated: Whether the stimulus is repeated. Default is True.
            trial_info: List of trial dicts (each with 'name' and 'ntrigger').
                If None, defaults to the standard 8-direction protocol
                [0, 180, 45, 225, 90, 270, 135, 315].
            framerate: Stimulus frame rate in Hz. Default is 60 Hz.
            snippet_base_dt: Baseline window (s) subtracted from each trial (median), as in Baden et al. 2016.
                Default is 5 frames at 7.8125 Hz. None disables it. Without it, slow drift shared by the
                consecutive opposite directions biases OsDsIndexes towards orientation selectivity.
            trigger_delay: Snippets start this long (s) after each trigger, stored as `stim_dict['trigger_delay']`.
                Default is 4 frames at 7.8125 Hz as in Baden et al. 2016. The RGC classifier (Baden16TracesV2)
                expects the moving bar time component to be aligned like this, so changing it misaligns the bar
                response in the classifier. None: no delay (snippets start at the trigger).
            bardx: Bar width in micrometers.
            bardy: Bar height in micrometers.
            velumsec: Bar velocity in micrometers per second.
            tmovedurs: Movement duration in seconds.
            stim_dict_other: Additional key-value pairs to merge into the
                stimulus dict.
            stim_path: Optional source stimulus file in the configured reference store.
            alias: Custom alias string; defaults to a standard moving-bar alias
                if None.
            stim_hash_list: md5 hashes of the QDSpy stimulus scripts of this stimulus, as in the QDSpy logs.
                Used by `PresentationLog` to match presentations with their log entries.
            stim_name_list: QDSpy stimulus file names (without extension) of this stimulus, as in the QDSpy logs.
                Fallback of `PresentationLog` if no hash matches.
            skip_duplicates: If True, silently skip duplicate entries.
                Default is False.
        """

        if trial_info is None:
            trial_info = [dict(name=direction, ntrigger=1) for direction in (0, 180, 45, 225, 90, 270, 135, 315)]
            # ===============================================================================
            # Version "a574d90497d97ff9b93381f6b2eb207d"
            # Example users:
            # - Setup-1/Dominic/RGC_MovingBar.py (also used by Tom, Florentyna, Nadine, Ryan, Chenchen, "Colored noise/Klaudia")
            # Directions in script = [0, 180, 45, 225, 90, 270, 135, 315] resulting in:
            # - local QDSpy:       ↓, ↑, ↙, ↗, ←, →, ↖, ↘
            # - played on Setup 1: →, ←, ↗, ↙, ↑, ↓, ↖, ↘ (rotated 90° counterclockwise and then flipped upside-down)
            # - played on Setup 3: →, ←, ↘, ↖, ↓, ↑, ↙, ↗ (rotated 90° counterclockwise)
            # ===============================================================================
            # Version "00bdaae87a8a50500c2063a68bfb3c1e"
            # Example users:
            # - Setup-1/Katrin/RGCs/DS.py
            # - Setup-3/Katrin/RGCs/DS.py
            # Directions in script = [0, 180, 45, 225, 90, 270, 135, 315] resulting in:
            # - local QDSpy:       ←, →, ↖, ↘, ↑, ↓, ↗, ↙
            # - played on Setup 1: ↑, ↓, ↖, ↘, ←, →, ↙, ↗ (rotated 90° counterclockwise and then flipped upside-down)
            # - played on Setup 3: ↓, ↑, ↙, ↗, ←, →, ↖, ↘ (rotated 90° counterclockwise)
            # ===============================================================================
            # Versions "bc083a0411701c4141e7b55f6a9c898b", "31ca3c0d0ce464357ee7a7f5b57849c5",
            # "12639d80b25ba813db5d5fbf01b6bc13" and "3913b988eb2bcc55e363d1d9d3dcbea9" (md5 of the compiled .pickle)
            # Example users:
            # - Setup-1 and 3/Chenchen/RGC_MovingBar.py (bc083a04), Setup-1/Alina/RGC_MovingBar.py (31ca3c0d),
            #   Setup-3/Dominic/RGC_MovingBar.py (12639d80), Setup-1/RGC_MovingBar_2.py (3913b988)
            # Same script as "a574d90497d97ff9b93381f6b2eb207d" except for the background colour, so same directions.
            # See DEFAULT_MB_VERSIONS in djimaging/utils/stimulator.py.
            # ===============================================================================
            # Version "???"
            # Example users:
            # - Setup-2/Klaudia/RGC_MovingBar???
            # Directions in script = ??? resulting in:
            # ???
            # ===============================================================================
            # Version "???"
            # Example users:
            # - Setup-2/Katrin/RGC_MovingBar???
            # Directions in script = ??? resulting in:
            # ???

        if alias is None:
            alias = "mb_mbar_bar_movingbar"

        stim_dict = {
            "bardx": bardx,
            "bardy": bardy,
            "velumsec": velumsec,
            "tmovedurs": tmovedurs,
        }
        if trigger_delay is not None:
            stim_dict["trigger_delay"] = trigger_delay
        if stim_dict_other is not None:
            stim_dict.update(stim_dict_other)

        stim_dict.update(log_identifiers(stim_hash_list, stim_name_list))

        self.add_stimulus(
            stim_name=stim_name,
            stim_family=stim_family,
            alias=alias,
            ntrigger_rep=ntrigger_rep,
            isrepeated=isrepeated,
            snippet_base_dt=snippet_base_dt,
            framerate=framerate,
            trial_info=trial_info,
            stim_path=stim_path,
            stim_dict=stim_dict,
            skip_duplicates=skip_duplicates,
            unique_alias=True,
        )
