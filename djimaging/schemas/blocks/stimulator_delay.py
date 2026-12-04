from djimaging.schemas.blocks.stimulator import *
from djimaging.tables import stimulator


# Stimulator delay measured from the light artifact of the chirp recordings (raw .smp files), to check the delays of
# Stimulator. Only measures: the pipeline keeps using Stimulator.stimulator_delay_ms.
@schema
class LightArtifactDelay(stimulator.LightArtifactDelayTemplate):
    presentation_table = Presentation
    stimulus_table = Stimulus
    experiment_stimulator_table = ExperimentStimulator
