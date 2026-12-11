from djimaging.schemas.blocks.core import *
from djimaging.tables import receptivefield


# Receptive fields from movies (e.g. mouse cam): ridge or group-lasso fits on a B-spline basis, penalty selected on
# held-out test repeats
@schema
class MovieRfParams(receptivefield.MovieRfParamsTemplate):
    stimulus_table = Stimulus


@schema
class MovieRf(receptivefield.MovieRfTemplate):
    params_table = MovieRfParams
    stimulus_table = Stimulus
    presentation_table = Presentation
    traces_table = PreprocessTraces


@schema
class SplitMovieRfParams(receptivefield.SplitRFParamsTemplate):
    _color_idxs = (0, 1)  # Colors of the movie (mouse cam: green, UV)


@schema
class SplitMovieRf(receptivefield.SplitRFTemplate):
    rf_table = MovieRf
    split_rf_params_table = SplitMovieRfParams


@schema
class FitSRFJointMovieRfParams(receptivefield.FitSRFJointParamsTemplate):
    pass


@schema
class FitSRFJointMovieRf(receptivefield.FitSRFJointTemplate):
    split_rf_table = SplitMovieRf
    stimulus_table = Stimulus
    params_table = FitSRFJointMovieRfParams
