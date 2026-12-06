from abc import abstractmethod
from copy import deepcopy

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt

from djimaging.utils.receptive_fields.temporal_rf_utils import compute_polarity_and_peak_idxs
from djimaging.utils.receptive_fields.split_rf_utils import compute_explained_rf, resize_srf, merge_strf, split_strf
from djimaging.utils import math_utils
from djimaging.utils.dj_storage import load_array
from djimaging.utils.dj_utils import get_primary_key, key_restriction
from djimaging.utils.plot_utils import plot_srf, plot_trf, plot_signals_heatmap
from djimaging.utils.trace_utils import sort_traces


def fetch1_rf_time(rf_table: dj.Table | type[dj.Table], key: dict) -> np.ndarray:
    """Load RF times from the RF row, its model dictionary, or its params table."""
    try:
        rf_time = (rf_table & key).fetch1('rf_time')
    except dj.DataJointError:
        try:
            rf_time = (rf_table & key).fetch1('model_dict')['rf_time']
        except dj.DataJointError:
            rf_time = (rf_table.params_table & key).fetch1('rf_time')
    return load_array(rf_time)


class SplitRFParamsTemplate(dj.Lookup):
    database = ""
    _color_idxs = None

    @property
    def definition(self):
        definition = """
        split_rf_params_id: int32 # unique param set id
        """
        if self._color_idxs:
            definition += """
            color_idx: int32
        """
        definition += """
        ---
        method : varchar(63)  # Method used to split RF, currently available are SVD, STD, and MAX
        blur_std : float32
        blur_npix : int64
        upsample_srf_scale : int64
        peak_nstd : float32  # How many standard deviations does a peak need to be considered peak?
        npeaks_max : int64 # Maximum number of peaks, ignored if zero
        """

        return definition

    def add_default(self, skip_duplicates=False, **params):
        """Add default preprocess parameter to table"""
        key = dict(
            split_rf_params_id=1,
            blur_std=1.,
            blur_npix=1,
            method='SVD',
            upsample_srf_scale=0,
            peak_nstd=1,
            npeaks_max=0,
        )
        key.update(**params)

        if self._color_idxs:
            for color_idx in self._color_idxs:
                key['color_idx'] = color_idx
                self.insert1(key, skip_duplicates=skip_duplicates)
        else:
            self.insert1(key, skip_duplicates=skip_duplicates)


class SplitRFTemplate(dj.Computed):
    database = ""
    _max_dt_future = np.inf

    @property
    def definition(self):
        definition = '''
        # Compute basic receptive fields
        -> self.rf_table
        -> self.split_rf_params_table
        ---
        srf: <blob>  # spatio receptive field
        trf: <blob>  # temporal receptive field
        polarity : int32  # Polarity of the RF, 1 for positive, -1 for negative
        split_qidx : float32  # Quality index as explained variance of the sRF tRF split between 0 and 1
        trf_peak_idxs : <blob>  # Indexes of peaks in tRF
        '''
        return definition

    @property
    def key_source(self):
        try:
            return self.rf_table.proj() * self.split_rf_params_table.proj()
        except (AttributeError, TypeError):
            pass

    @property
    @abstractmethod
    def rf_table(self):
        pass

    @property
    @abstractmethod
    def split_rf_params_table(self):
        pass

    def _make_compute(
            self, strf, rf_time, method, blur_std, blur_npix, upsample_srf_scale, peak_nstd, npeaks_max):

        # Get tRF and sRF
        srf, trf, split_qidx = split_strf(
            strf, method=method, blur_std=blur_std, blur_npix=blur_npix, upsample_srf_scale=upsample_srf_scale)

        # Make tRF always positive, so that sRF reflects the polarity of the RF
        polarity, peak_idxs = compute_polarity_and_peak_idxs(
            rf_time=rf_time, trf=trf, nstd=peak_nstd, npeaks_max=npeaks_max if npeaks_max > 0 else None,
            max_dt_future=self._max_dt_future)

        if split_qidx is None:
            strf_fit = merge_strf(srf=resize_srf(srf, output_shape=strf.shape[1:]), trf=trf)
            # sRF and tRF of these methods are not jointly normalized: compare with the least-squares scaled product
            strf_fit *= np.sum(strf_fit * strf) / np.sum(strf_fit ** 2)
            split_qidx = compute_explained_rf(strf, strf_fit)

        if (method.lower() in ['svd']) and (polarity == -1):
            srf *= -1
            trf *= -1
            polarity = 1

        return srf, trf, polarity, split_qidx, peak_idxs

    def make(self, key):
        # Get data
        strf = load_array((self.rf_table() & key).fetch1("rf"))
        rf_time = self.fetch1_rf_time(key=key)

        # Get preprocess params
        method, blur_std, blur_npix, upsample_srf_scale, peak_nstd, npeaks_max = (
                self.split_rf_params_table & key).fetch1(
            'method', 'blur_std', 'blur_npix', 'upsample_srf_scale', 'peak_nstd', 'npeaks_max')

        if ('color_idx' in key) and (strf.ndim == 4):
            # Params per colour: split only the key's colour, with its params
            strf = strf[:, :, :, key['color_idx']]

        n_colors = 1 if strf.ndim <= 3 else strf.shape[3]

        entries = []
        for i in range(n_colors):
            srf_i, trf_i, polarity_i, split_qidx_i, peak_idxs_i = self._make_compute(
                strf[:, :, :, i] if n_colors > 1 else strf,
                rf_time, method, blur_std, blur_npix, upsample_srf_scale, peak_nstd, npeaks_max)

            # Save
            entry = deepcopy(key)
            entry['srf'] = srf_i.astype(np.float32)
            entry['trf'] = trf_i.astype(np.float32)
            entry['polarity'] = polarity_i
            entry['split_qidx'] = split_qidx_i
            entry['trf_peak_idxs'] = peak_idxs_i

            if n_colors > 1:
                entry['color_idx'] = i

            entries.append(entry)

        self.insert(entries)

    def fetch1_rf_time(self, key: dict) -> np.ndarray:
        return fetch1_rf_time(self.rf_table, key)

    def plot1(self, key=None):
        key = get_primary_key(table=self, key=key)

        rf_time = self.fetch1_rf_time(key=key)
        srf, trf, peak_idxs = (self & key).fetch1("srf", "trf", "trf_peak_idxs")
        srf, trf, peak_idxs = load_array(srf), load_array(trf), load_array(peak_idxs)

        fig, axs = plt.subplots(1, 2, figsize=(8, 3), sharex='col')

        ax = axs[0]
        plot_srf(srf, ax=ax)
        ax.set_title('sRF')

        ax = axs[1]
        plot_trf(trf, t_trf=rf_time, peak_idxs=peak_idxs, ax=ax)

        plt.tight_layout()
        plt.show()

    def plot(self, restriction=None, sort=False):
        restriction = key_restriction(restriction)

        trf = math_utils.padded_vstack((self & restriction).to_arrays('trf'))

        if sort:
            trf = sort_traces(trf)

        ax = plot_signals_heatmap(signals=trf)
        ax.set(title='tRF')
        plt.show()
