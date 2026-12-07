"""
Table for Light Artifact

Example usage:

from djimaging.tables import misc

@schema
class LightArtifact(misc.LightArtifactTemplate):
    userinfo_table = UserInfo
    presentation_table = Presentation
    raw_params_table = RawDataParams
    stimulus_table = Stimulus
"""
from abc import abstractmethod

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt

from djimaging.autorois.corr_roi_mask_utils import stack_corr_image
from djimaging.tables.core.averages import compute_upsampled_average
from djimaging.tables.core.snippets import get_aligned_snippets_times
from djimaging.utils.dj_storage import load_array, local_path
from djimaging.utils.dj_utils import get_primary_key
from djimaging.utils.math_utils import normalize
from djimaging.utils.scanm import read_utils
from djimaging.utils.snippet_utils import split_trace_by_reps


class LightArtifactTemplate(dj.Computed):
    """DataJoint computed table template for the normalized mean light artifact trace.

    The artifact is read from the first pixel of each line of the cropped stack (as stored in .h5 files and read
    from .smp files with cropping), where it is still clearly visible. This gives the same value for .h5 and .smp
    files. The line offset and retrace pixels outside the crop, used by `djimaging.utils.light_artifact` (raw .smp
    only, e.g. for LightArtifactDelay), are the other valid definition.
    """

    database = ""
    _use_main_channel = True
    _f_resample = 60.  # Hz

    @property
    def definition(self) -> str:
        definition = """
        -> self.presentation_table
        ---
        light_artifact : <blob>  # Normalized mean light artifact trace in line precision
        triggertimes_rel : <blob> # Relative triggertimes
        """
        return definition

    @property
    def key_source(self):
        try:
            return self.presentation_table.proj()
        except (AttributeError, TypeError):
            pass

    @property
    @abstractmethod
    def presentation_table(self):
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
    def stimulus_table(self):
        pass

    def make(self, key: dict) -> None:
        """Compute and insert the normalized mean light artifact for a given presentation.

        Args:
            key: DataJoint primary key dict identifying the presentation entry.
        """
        filepath_ref = (self.presentation_table & key).fetch1('pres_data_file')
        from_raw_data = (self.raw_params_table & key).fetch1('from_raw_data')
        main_name, alt_name = self.userinfo_table().get_stack_names(key)
        data_name = main_name if self._use_main_channel else alt_name
        if data_name is None:
            raise ValueError('There is no alternative channel, set _use_main_channel=True')

        with local_path(filepath_ref, self.presentation_table._filepath_store) as filepath:
            stack = read_utils.load_stacks(filepath, from_raw_data, ch_names=(data_name,))[0][data_name]
        light_artifact = stack[0, :, :].T.flatten()  # First pixel of each line of the cropped stack (see class doc)

        ntrigger_rep = (self.stimulus_table() & key).fetch1('ntrigger_rep')
        triggertimes = load_array((self.presentation_table() & key).fetch1('triggertimes'))
        line_duration = (self.presentation_table.ScanInfo & key).to_arrays('line_duration')

        times = np.arange(light_artifact.size) * line_duration

        snippets, snippets_times, triggertimes_snippets, droppedlastrep_flag = split_trace_by_reps(
            light_artifact, times, triggertimes, ntrigger_rep, allow_drop_last=True, pad_trace=False)

        triggertimes_rel = np.mean(triggertimes_snippets - triggertimes_snippets[0, :], axis=1)
        average = np.mean(snippets, axis=1)
        average = normalize(average, norm_kind='zero_one')

        self.insert1(dict(key, light_artifact=average, triggertimes_rel=triggertimes_rel))

    def plot1(self, key: dict = None) -> None:
        key = get_primary_key(self, key=key)
        light_artifact = load_array((self & key).fetch1('light_artifact'))
        line_duration = (self.presentation_table.ScanInfo & key).to_arrays('line_duration')
        triggertimes_rel = load_array((self & key).fetch1('triggertimes_rel'))

        time = np.arange(light_artifact.size) * line_duration

        fig, ax = plt.subplots(1, 1, figsize=(10, 4))
        ax.plot(time, light_artifact)

        ax.vlines(triggertimes_rel, ymin=np.min(light_artifact), ymax=np.max(light_artifact), colors='r',
                  linestyles='--')

        plt.show()
