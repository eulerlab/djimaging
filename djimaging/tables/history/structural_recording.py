"""Structural recordings that are not fields: the optic disc, the retinal outline and other structures (e.g. tiles of
a blood vessel scan), with their images.

Which recordings are structural is decided by the file name and the aliases of `UserInfo` (`opticdisk_alias`,
`outline_alias`, `structure_alias`), see `djimaging.utils.filesystem_utils.get_file_info_row`. Such recordings never
become a Field or a Presentation. Optic disc recordings are only registered here (series 'optic disc', with their
image, also if there are several); the optic disc position of the location tables is `OpticDisk`, which can also come
from the .ini file and uses the first optic disc recording if there are several.

Recordings of one series (e.g. `M1_RR_Vessels_0`, `M1_RR_Vessels_1`, ... or `M1_RR_outline1`, `M1_RR_outline2`, ...)
share their `series` label; `series_num` is the number in the file name. Stage position and scan area are in
`ExpHistory.Recording` (`absx`, `absy`, `absz`, `pixel_size_um`, `nxpix`, `nypix`).
"""
from __future__ import annotations

from abc import abstractmethod

import datajoint as dj
import numpy as np

from djimaging.utils import exp_history_utils


class StructuralRecordingTemplate(dj.Computed):
    database = ""
    kinds = ('od', 'outline', 'structure')  # recording kinds of ExpHistory.Recording in this table
    image_channels = None  # channels to store, e.g. ('wDataCh0', 'wDataCh1'); None: all
    _from_raw_data = False  # use the parts of the .smp (True) or .h5 (False) file name, falls back to the other
    # Optional: Field table. If bound, series labels use its primary key parts (as the field labels of the exposure
    # history report, e.g. `Vessels/RR/control`), else `field` and `region`.
    field_table = None

    @property
    def definition(self):
        definition = """
        # Structural recording that is not a field: optic disc, retinal outline or other structure (e.g. vessel tile)
        -> self.exp_history_table.Recording
        ---
        series : varchar(191)  # shared by a series, e.g. Vessels/RR for M1_RR_Vessels_<n>; optic disc: 'optic disc'
        series_num = NULL : int32  # number of the recording in its series, from the file name; NULL: none
        image_source = NULL : enum('h5', 'smp')  # file the images were read from; NULL: none, see image_issue
        image_issue = NULL : varchar(1000)  # why no image could be read
        """
        return definition

    @property
    @abstractmethod
    def exp_history_table(self):
        pass

    @property
    def key_source(self):
        try:
            kinds = ', '.join(f"'{k}'" for k in self.kinds)
            return (self.exp_history_table.Recording & f"kind in ({kinds})").proj()
        except (AttributeError, TypeError):
            pass

    class StackAverages(dj.Part):
        @property
        def definition(self):
            definition = """
            # Image per channel: median over time (max projection of z-stacks)
            -> master
            ch_name : varchar(32)  # name of the channel
            ---
            ch_average : <npy@processed>  # 2D image (x, y); large and many per experiment, as HighRes
            """
            return definition

    def _series_key_names(self) -> list:
        if self.field_table is not None:
            return list(self.field_table().new_primary_keys)
        return ['field', 'region']

    def make(self, key: dict) -> None:
        """Series label and number from the file name, images from the .h5 file, else the .smp file. A recording
        whose file cannot be read is inserted without images (`image_issue`), so that it is not retried."""
        from djimaging.tables.history.exp_history import _preferred_name_info

        recording_table = self.exp_history_table.Recording
        rec = (recording_table & key).fetch1()
        user = (self.exp_history_table.userinfo_table & key).fetch1()
        info = _preferred_name_info(rec['name_info'] or {}, self._from_raw_data)
        if rec['kind'] == 'od':
            series, num = 'optic disc', None
        else:
            series, num = exp_history_utils.structural_series(
                info, rec['kind'], exp_history_utils.landmark_aliases(user), self._series_key_names())
        imgs, source, issue = exp_history_utils.recording_images(
            rec['h5_file'], rec['smp_file'], rec['scan_type'], channels=self.image_channels,
            store=recording_table._filepath_store)

        self.insert1(dict(key, series=series or rec['kind'], series_num=num, image_source=source, image_issue=issue))
        if imgs:
            self.StackAverages().insert([dict(key, ch_name=ch, ch_average=np.asarray(img, dtype=np.float32))
                                         for ch, img in imgs.items()])

    def plot_series(self, key: dict | None = None, series: str | None = None, ch_name: str = 'wDataCh0', ax=None,
                    cmap: str = 'gray'):
        """Images of a series at their stage positions (x index along +absx, y index along +absy, as in the field
        map of the exposure history report; the scan angle is ignored).

        Parameters
        ----------
        key : dict | None
            Restriction, e.g. an experiment key. Default: the first experiment.
        series : str | None
            Series label. Default: the first series of the restriction.
        ch_name : str
            Channel to show.
        """
        import matplotlib.pyplot as plt

        from djimaging.utils.dj_storage import load_array

        restriction = (self & (key or {})) & (dict(series=series) if series is not None else {})
        first = restriction.to_dicts()[0]
        exp_key = {k: first[k] for k in self.exp_history_table().primary_key}
        series = first['series']
        rows = ((self & exp_key & dict(series=series)) * self.exp_history_table.Recording.proj(
            'absx', 'absy', 'pixel_size_um', 'nxpix', 'nypix')).to_dicts()
        averages = dict(zip(*(self.StackAverages & exp_key & dict(ch_name=ch_name)).to_arrays(
            'rec_name', 'ch_average')))
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 8))
        for r in rows:
            img = averages.get(r['rec_name'])
            if img is None or r['absx'] is None or r['pixel_size_um'] is None or r['nypix'] is None:
                continue
            w, h = r['pixel_size_um'] * r['nxpix'], r['pixel_size_um'] * r['nypix']
            ax.imshow(load_array(img).T, origin='lower', cmap=cmap, extent=(
                r['absx'] - w / 2, r['absx'] + w / 2, r['absy'] - h / 2, r['absy'] + h / 2))
            ax.text(r['absx'], r['absy'], r['series_num'] if r['series_num'] is not None else r['rec_name'],
                    ha='center', va='center', color='r', fontsize=7)
        ax.autoscale()
        ax.set(aspect='equal', xlabel='absx [µm]', ylabel='absy [µm]', title=f"{series} ({ch_name})")
        return ax
