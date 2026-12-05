from djimaging.schemas.blocks.mb_direction import *
from djimaging.schemas.blocks.rf_offset import *
from djimaging.tables import stimulator


# Stimulus center offset estimated from RF positions (noise RFs and moving bar timing), to check the offsets of
# Stimulator. Only logs: the pipeline keeps using Stimulator.offset_relx_um / offset_rely_um.
@schema
class NoiseStimOffset(stimulator.NoiseStimOffsetTemplate):
    presentation_table = Presentation
    experiment_stimulator_table = ExperimentStimulator
    rf_roi_offset_table = RfRoiOffset
    rf_fit_table = FitGauss2DRF


@schema
class MbStimOffset(stimulator.MbStimOffsetTemplate):
    stimulus_table = Stimulus
    experiment_stimulator_table = ExperimentStimulator
    mb_direction_map_table = MbDirectionMap
    snippets_table = Snippets
    osds_table = OsDsIndexes
    roi_pos_wrt_field_table = RelativeRoiLocationWrtField

    class Roi(stimulator.MbStimOffsetTemplate.Roi):
        snippets_table = Snippets
