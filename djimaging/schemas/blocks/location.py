from djimaging.schemas.blocks.core import *
from djimaging.tables import location


# Recording location
@schema
class OpticDisk(location.OpticDiskTemplate):
    incl_region = False  # One entry per region (e.g. LR, RR) instead of per experiment?
    region_table = Region
    userinfo_table = UserInfo
    experiment_table = Experiment
    raw_params_table = RawDataParams


@schema
class RelativeFieldLocation(location.RelativeFieldLocationTemplate):
    field_table = Field
    opticdisk_table = OpticDisk


@schema
class RetinalFieldLocation(location.RetinalFieldLocationTemplate):
    relativefieldlocation_table = RelativeFieldLocation
    retina_orientation_table = RetinaOrientation
