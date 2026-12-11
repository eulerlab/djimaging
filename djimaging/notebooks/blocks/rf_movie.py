# %% [markdown]
# # Receptive fields: movies
#
# RFs from movies, e.g. mouse cam natural movies. Natural movies are correlated in space and time, so the RF is fitted
# with a penalty on a smooth B-spline basis (time x y x x x color), and the penalty is selected by how well the RF
# predicts the responses to the repeats of a held-out test sequence (`test_cc`).
#
# **Estimation**
# - `MovieRfParams`: per movie stimulus: the method (`ridge`: whitened STA; `group_lasso`: GLM with ReLU output,
#   green and UV weights of each basis function kept or zeroed together, needs JAX and is much faster on a GPU),
#   response (`fit_kind`), temporal downsampling of the movie (`stim_downsample`), RF duration, basis size (`df_t`,
#   `df_s`), the penalties (`alphas`), an optional spatial smoothness penalty (`smooth_s`, default 0.1 for the group
#   lasso) and how the penalty is selected (`alpha_selection`: `field` (default), one penalty per recording field, the
#   best test correlation averaged over its ROIs, which recovers RF shapes better than `roi`, the best per ROI).
# - `MovieRf`: the RF of each ROI at the selected penalty, the test correlation per penalty and repeat (`test_cc`,
#   `best_cc`) and the reliability of the responses to the test repeats (`response_reliability`).
#
# **Decomposition and fits**
# - `SplitMovieRfParams` / `SplitMovieRf`: splits the RF of each color into a spatial and a temporal RF (SVD).
# - `FitSRFJointMovieRfParams` / `FitSRFJointMovieRf`: (difference of) Gaussian fits of the spatial RFs of all colors.
#
# The movie must be stored in `Stimulus.stim_trace`, with `nframes_per_trigger`, `trigger_blocks` (training and test
# blocks) and the pixel size in `stim_dict`. For mouse cam movies (`MC<n>.npy`), set `movie_dir` below to attach them
# with `attach_movie`.

# %%
import os

import numpy as np

from djimaging.tables.receptivefield import attach_movie
from djimaging.utils.stimulator import load_mouse_cam_movie, mouse_cam_stim_dict

movie_dir = None  # Folder with the mouse cam movies MC<n>.npy, e.g. '/path/to/mc_arrays'
mc_bin_xy = 2  # Bin pixels: 2 gives 28 x 28 pixels of 25 um

if movie_dir is not None:
    for stim_name in np.unique((Presentation() & (Stimulus() & "stim_family='mouse_cam'")).to_arrays('stim_name')):
        mc_file = os.path.join(movie_dir, f'MC{int(stim_name[2:])}.npy')
        if not os.path.isfile(mc_file):
            print(f"Movie of {stim_name} not found, skipped: {mc_file}")
            continue
        if attach_movie(Stimulus, stim_name, load_mouse_cam_movie(mc_file, bin_xy=mc_bin_xy),
                        mouse_cam_stim_dict(bin_xy=mc_bin_xy), trigger_rate=1. / 5., movie_file=mc_file):
            print(f"Attached {stim_name}")

# %%
MovieRfParams().add_default(movie_rf_params_id=1, method='ridge', skip_duplicates=True)
MovieRfParams().add_default(movie_rf_params_id=2, method='group_lasso', skip_duplicates=True)
MovieRfParams()

# %%
# One presentation (all its ROIs) per job. The features of a movie are computed once and reused for its presentations.
MovieRf().populate("movie_rf_params_id=1", display_progress=True)
MovieRf()

# %%
# Group lasso: needs JAX, use a GPU
MovieRf().populate("movie_rf_params_id=2", display_progress=True)

# %%
plot_if_data(MovieRf(), method='plot')

# %%
plot_if_data(MovieRf(), key=None)

# %%
SplitMovieRfParams().add_default(skip_duplicates=True)
SplitMovieRf().populate(display_progress=True)
SplitMovieRf()

# %%
plot_if_data(SplitMovieRf(), key=None)

# %%
FitSRFJointMovieRfParams().add_default(skip_duplicates=True)
FitSRFJointMovieRf().populate(display_progress=True)
FitSRFJointMovieRf()

# %%
plot_if_data(FitSRFJointMovieRf(), key=None)
