from .rgc_classifier_v2 import ClassifierV2Template
from .baden16_traces_v2 import Baden16TracesV2Template
from .baden16_traces_v3 import Baden16TracesV3Template
from .celltype_assignment_v2 import CelltypeAssignmentV2Template, extract_features

"""
Improved classifier for RGCs used Baden et al. 2016 dataset.

Example usage:

from djimaging.tables import classifier_v2

@schema
class Baden16TracesV3(classifier_v2.Baden16TracesV3Template):
    # V3: median over chirp repetitions (as the training data) and a 'baden16' mode that reproduces the training
    # chirps for the Baden et al. 2016 recordings themselves; see baden16_traces_v3.py. V2 (mean) is kept unchanged.
    _stim_name_chirp = 'gChirp'
    _stim_name_bar = 'movingbar'
    _baden16_restriction = None  # e.g. "experimenter='Franke_Baden16'"

    traces_table = Traces
    presentation_table = Presentation
    stimulus_table = Stimulus
    osds_table = OsDsIndexes
    experiment_stimulator_table = ExperimentStimulator  # only needed with _baden16_restriction


@schema
class ClassifierV2(classifier_v2.ClassifierV2Template):
    pass


@schema
class CelltypeAssignmentV2(classifier_v2.CelltypeAssignmentV2Template):
    classifier_table = ClassifierV2
    baden_trace_table = Baden16TracesV3
    field_table = Field
    roi_table = Roi
"""
