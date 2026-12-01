"""
Regions of an experiment, e.g. the pieces of a retina (LR, RR) recorded in one experiment.

`Region` is the only table that defines the `region` attribute. Field, RetinaOrientation (one entry per region) and
OpticDisk (one entry per region) reference it, so that `region` has the same lineage in all of them. DataJoint 2 joins,
restrictions and cascading deletes need this: a table below two parents that each defined their own `region` cannot be
restricted by both.

Field inserts the regions it finds in the file names (missing region: 'N/A'), so there is nothing to populate.

Example usage:

from djimaging.tables import core

@schema
class Region(core.RegionTemplate):
    experiment_table = Experiment


@schema
class Field(core.FieldTemplate):
    incl_region = True
    region_table = Region
    ...
"""
from abc import abstractmethod

import datajoint as dj


class RegionTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = """
        # region of an experiment (e.g. a piece of the retina), inserted by Field from the file names
        -> self.experiment_table
        region   :varchar(16)    # region (e.g. LR or RR); 'N/A' if the file names have none
        """
        return definition

    @property
    @abstractmethod
    def experiment_table(self):
        pass
