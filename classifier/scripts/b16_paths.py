"""Paths of the Baden 2016 chirp analysis. Defaults are for the Windows laptop; override with environment variables,
e.g. on the cluster:

    export B16_DATA_ROOT=/gpfs01/euler/data/Data/
    export B16_MAT=/gpfs01/euler/data/Resources/Classifier/BadenEtAl_RGCs_2016_v1.mat
    export B16_CLASSIFIER_DIR=/gpfs01/euler/data/Resources/Classifier_v2
    export B16_ALLGCL2_REPO=~/github/djimaging-all_gcl_v2
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def _env(name, default):
    return os.path.expanduser(os.environ.get(name, default))


# Root of the raw data; baden16_data_dict paths ('Franke/<date>/1/Raw/...') are relative to it. Read only.
DATA_ROOT = os.path.join(_env('B16_DATA_ROOT', 'U:/Data/'), '')
# Published Baden et al. 2016 export (chirp_avg, cell_id, rois, structural, ...)
BADEN_MAT = _env('B16_MAT', 'C:/Users/joesterle/github/imaging_2p_data/BadenEtAl_RGCs_2016_v1.mat')
# RGC classifier v2: rgc_classifier_v2_sklearn_1_7.pkl, RGCData_postprocessed.mat, chirp_feats.npz, bar_feats.npz
CLASSIFIER_DIR = _env('B16_CLASSIFIER_DIR', 'U:/Resources/Classifier_v2')
# Checkout of djimaging-all_gcl_v2 (dji_allgcl2.utils.baden16_data_dict, dji_allgcl2.scripts.match_baden16_fields)
ALLGCL2_REPO = _env('B16_ALLGCL2_REPO', 'C:/Users/joesterle/github/eulerlab/djimaging-all_gcl_v2')
# Cache written by the scripts: b16.npz, fields/<k>.pkl (git-ignored)
CACHE_DIR = _env('B16_CACHE_DIR', os.path.join(_HERE, '..', 'data'))
# Small result files (committed)
RESULTS_DIR = _env('B16_RESULTS_DIR', os.path.join(_HERE, '..', 'results'))


def add_allgcl2_to_path():
    if ALLGCL2_REPO not in sys.path:
        sys.path.insert(0, ALLGCL2_REPO)


def cache_dir_from_argv(i=1):
    """Cache folder from sys.argv[i] if given (old calling convention), else CACHE_DIR."""
    return sys.argv[i] if len(sys.argv) > i else CACHE_DIR
