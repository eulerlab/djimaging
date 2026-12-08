"""
Offset of the stimulus center from the scan field center, estimated from RF positions, to check
`Stimulator.offset_relx_um` / `offset_rely_um`.

Method and caveats: `djimaging.utils.stim_offset`. The tables only log the estimates; the pipeline keeps using the
offsets of the assigned `Stimulator` row. `estimates()` proposes one value per stimulator from the per-presentation
means (`ok`: enough fields and a mean clearly different from zero).

- `NoiseStimOffset`: mean RF - ROI offset per noise presentation, from `RfRoiOffset` (ROIs with `rf_qidx` above
  `_rf_qidx_min`).
- `MbStimOffset`: RF centers from the moving bar response timing per ROI (part table `Roi`) and their mean RF - ROI
  offset per moving bar presentation (ROIs with `d_qi` above `_d_qi_min` and a repetition SD below `_max_rep_sd_um`).
  Needs the field directions of `MbDirectionMap` (moving bar version known).

Example usage:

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

NoiseStimOffset().populate(display_progress=True)
NoiseStimOffset().estimates()  # one row per Stimulator: table offset, mean RF - ROI offset, proposed offset, ok
"""
from __future__ import annotations

from abc import abstractmethod

import datajoint as dj
import numpy as np
import pandas as pd

from djimaging.utils import stim_offset
from djimaging.utils.dj_storage import load_array

_SUMMARY_ATTRIBUTES = """
        n_rois                  : int32     # ROIs used for the summary
        rf_roi_relx_um = null   : float32   # mean RF center minus ROI position along XCoord
        rf_roi_rely_um = null   : float32   # mean RF center minus ROI position along YCoord
        sem_relx_um = null      : float32   # SEM over ROIs
        sem_rely_um = null      : float32   # SEM over ROIs
        median_relx_um = null   : float32
        median_rely_um = null   : float32
"""


def _check_unique_rois(rows: list[dict], roi_pk: list[str], key: dict, attr: str) -> None:
    roi_keys = [tuple(r[k] for k in roi_pk) for r in rows]
    if len(set(roi_keys)) != len(roi_keys):
        raise ValueError(f"Several parameter sets per ROI for {key}: set `{attr}` to select one.")


class _StimOffsetSummaryMixin:
    """Per-presentation rows next to the assigned stimulator, and estimates per stimulator."""
    _min_fields = 10  # `ok` of the estimates: at least this many presentations ...
    _z_min = 3.  # ... and a mean more than this many SEM from zero

    def fields(self) -> pd.DataFrame:
        """One row per presentation with the assigned stimulator and its table offsets."""
        stimulator_table = self.experiment_stimulator_table.stimulator_table
        # proj first: ExperimentStimulator and Stimulator both have a non-key `confidence`
        assigned = self.experiment_stimulator_table.proj('stimulator_id') * stimulator_table.proj(
            'setupid', 'offset_relx_um', 'offset_rely_um')
        return (self * assigned).to_pandas().reset_index()

    def estimates(self, min_fields: int | None = None, z_min: float | None = None) -> pd.DataFrame:
        """One row per Stimulator: table offset, mean RF - ROI offset over presentations (+- SEM), proposed offset."""
        df = self.fields()
        if len(df) == 0:
            return df
        return stim_offset.stimulator_offset_estimates(
            df, min_fields=self._min_fields if min_fields is None else min_fields,
            z_min=self._z_min if z_min is None else z_min)

    def plot_estimates(self):
        """Per stimulator: mean RF - ROI offset per presentation and the mean +- SEM over presentations."""
        import matplotlib.pyplot as plt
        df, df_est = self.fields(), self.estimates()
        if len(df_est) == 0:
            return None
        fig, axs = plt.subplots(1, 2, figsize=(12, 0.4 * len(df_est) + 1.5), sharey=True)
        for ax, axis in zip(axs, ['relx', 'rely']):
            for i, row in df_est.reset_index(drop=True).iterrows():
                d = df[(df.stimulator_id == row.stimulator_id) & (df.n_rois > 0)]
                y_jitter = np.random.default_rng(i).uniform(-0.2, 0.2, len(d))
                ax.plot(d[f'rf_roi_{axis}_um'], i + y_jitter, '.', c='gray', alpha=0.5)
                ax.errorbar(row[f'rf_roi_{axis}_um'], i, xerr=row[f'sem_{axis}_um'], fmt='o',
                            c='C2' if row.ok else 'C0')
            ax.axvline(0, c='k', lw=0.5)
            ax.set(xlabel=f'RF - ROI along {"XCoord" if axis == "relx" else "YCoord"} [um]')
        axs[0].set_yticks(range(len(df_est)), [f'{s} (n={n})' for s, n in zip(df_est.stimulator_id, df_est.n_fields)])
        axs[0].invert_yaxis()
        fig.suptitle(f'{self.__class__.__name__}: per presentation (gray), mean +- SEM over presentations '
                     f'(green: ok)')
        plt.tight_layout()
        return fig


class NoiseStimOffsetTemplate(_StimOffsetSummaryMixin, dj.Computed):
    database = ""
    _rf_qidx_min = 0.55  # ROIs with rf_qidx above this
    _rf_restriction = None  # Restriction of rf_roi_offset_table, if there are several parameter sets per ROI

    @property
    def definition(self):
        definition = """
        # Mean RF - ROI offset of a noise presentation (estimate of the stimulus center offset, logging only)
        -> self.presentation_table
        -> self.experiment_stimulator_table
        ---
        rf_qidx_min             : float32   # ROIs with rf_qidx above this
        """ + _SUMMARY_ATTRIBUTES
        return definition

    @property
    @abstractmethod
    def presentation_table(self):
        pass

    @property
    @abstractmethod
    def experiment_stimulator_table(self):
        pass

    @property
    @abstractmethod
    def rf_roi_offset_table(self):
        pass

    @property
    @abstractmethod
    def rf_fit_table(self):
        pass

    @property
    def key_source(self):
        try:
            return ((self.presentation_table.proj() * self.experiment_stimulator_table.proj())
                    & self.rf_roi_offset_table.proj())
        except (AttributeError, TypeError):
            pass

    def make(self, key):
        rf_roi = self.rf_roi_offset_table & key
        if self._rf_restriction is not None:
            rf_roi = rf_roi & self._rf_restriction
        rows = ((rf_roi * self.rf_fit_table.proj('rf_qidx')) & f"rf_qidx > {self._rf_qidx_min}").proj(
            'relx_rf_roi_um', 'rely_rf_roi_um').to_dicts()
        roi_pk = self.rf_roi_offset_table.roi_pos_wrt_field_tab().primary_key
        _check_unique_rois(rows, roi_pk, key, '_rf_restriction')
        dx = np.array([r['relx_rf_roi_um'] for r in rows], dtype=float)
        dy = np.array([r['rely_rf_roi_um'] for r in rows], dtype=float)
        valid = np.isfinite(dx) & np.isfinite(dy)
        self.insert1(dict(**key, rf_qidx_min=self._rf_qidx_min, **stim_offset.summarize_offsets(dx[valid], dy[valid])))


class MbStimOffsetTemplate(_StimOffsetSummaryMixin, dj.Computed):
    database = ""
    _d_qi_min = 0.6  # ROIs with d_qi above this ...
    _max_rep_sd_um = 50.  # ... and a SD of the per-repetition centers below this are used for the summary
    _speed_um_s = 1000.  # Bar speed if the stimulus has no `velumsec` in stim_dict
    _fs = 0.01  # Time step of the resampled responses (s)
    _max_lag_s = 0.7  # Largest lag between directions (s)
    _snippets_restriction = None  # Restriction of snippets_table, if there are several parameter sets per ROI

    @property
    def definition(self):
        definition = """
        # Mean RF - ROI offset of a moving bar presentation, RFs from the response timing (logging only)
        -> self.mb_direction_map_table
        ---
        speed_um_s              : float32   # bar speed used
        d_qi_min                : float32   # ROIs with d_qi above this ...
        max_rep_sd_um           : float32   # ... and a repetition SD below this are used
        n_rois_total            : int32     # ROIs with a bar RF center
        issue = null            : varchar(255)  # why there are no RF centers
        """ + _SUMMARY_ATTRIBUTES
        return definition

    class Roi(dj.Part):
        @property
        def definition(self):
            definition = """
            # Moving bar RF center of one ROI
            -> master
            -> self.snippets_table
            ---
            bar_relx_um = null      : float32   # RF center along XCoord relative to the field center
            bar_rely_um = null      : float32   # RF center along YCoord relative to the field center
            relx_rf_roi_um = null   : float32   # RF center minus ROI position along XCoord
            rely_rf_roi_um = null   : float32   # RF center minus ROI position along YCoord
            rep_sd_um = null        : float32   # SD of the per-repetition RF centers (RMS over both axes)
            n_reps                  : int16     # repetitions
            d_qi                    : float32   # moving bar quality index (OsDsIndexes)
            used                    : bool      # used for the summary of the master
            """
            return definition

        @property
        @abstractmethod
        def snippets_table(self):
            """Bind in the schema as in the master (DataJoint resolves `self` of a part to its class)."""
            pass

    @property
    @abstractmethod
    def stimulus_table(self):
        pass

    @property
    @abstractmethod
    def experiment_stimulator_table(self):
        pass

    @property
    @abstractmethod
    def mb_direction_map_table(self):
        pass

    @property
    @abstractmethod
    def snippets_table(self):
        pass

    @property
    @abstractmethod
    def osds_table(self):
        pass

    @property
    @abstractmethod
    def roi_pos_wrt_field_table(self):
        pass

    @property
    def key_source(self):
        try:
            return self.mb_direction_map_table.proj() & self.snippets_table.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key):
        field_dirs_deg = np.asarray((self.mb_direction_map_table & key).fetch1('field_dirs_deg'), dtype=float)
        stim_dict = (self.stimulus_table & key).fetch1('stim_dict') or {}
        speed = float(stim_dict.get('velumsec') or self._speed_um_s)
        geometry = self.experiment_stimulator_table().get_geometry(key)
        master = dict(**key, speed_um_s=speed, d_qi_min=self._d_qi_min, max_rep_sd_um=self._max_rep_sd_um)

        if not np.all(np.isfinite(field_dirs_deg)):
            self.insert1(dict(master, n_rois_total=0, issue='field directions unknown (MbDirectionMap)',
                              **stim_offset.summarize_offsets([], [])))
            return

        snippets = self.snippets_table & key
        if self._snippets_restriction is not None:
            snippets = snippets & self._snippets_restriction
        rows = (snippets * self.osds_table.proj('d_qi') * self.roi_pos_wrt_field_table.proj(
            'relx_wrt_field', 'rely_wrt_field')).to_dicts()
        _check_unique_rois(rows, self.roi_pos_wrt_field_table().primary_key, key, '_snippets_restriction')

        parts = []
        for row in rows:
            triggertimes = np.asarray(load_array(row['triggertimes_snippets']), dtype=float)
            res = stim_offset.mb_rf_center(
                load_array(row['snippets']), load_array(row['snippets_t0']), np.atleast_2d(triggertimes)[0],
                row['snippets_dt'], field_dirs_deg, speed, fs=self._fs, max_lag_s=self._max_lag_s)
            bar_relx = res['relx_um'] + geometry['offset_relx_um']
            bar_rely = res['rely_um'] + geometry['offset_rely_um']
            used = bool(np.isfinite(bar_relx) and row['d_qi'] > self._d_qi_min
                        and np.isfinite(res['rep_sd_um']) and res['rep_sd_um'] <= self._max_rep_sd_um)
            part = {k: row[k] for k in self.snippets_table().primary_key}
            part.update(bar_relx_um=bar_relx, bar_rely_um=bar_rely,
                        relx_rf_roi_um=bar_relx - row['relx_wrt_field'],
                        rely_rf_roi_um=bar_rely - row['rely_wrt_field'],
                        rep_sd_um=res['rep_sd_um'], n_reps=res['n_reps'], d_qi=row['d_qi'], used=used)
            parts.append({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in part.items()})

        used = [p for p in parts if p['used']]
        summary = stim_offset.summarize_offsets([p['relx_rf_roi_um'] for p in used],
                                                [p['rely_rf_roi_um'] for p in used])
        n_total = sum(p['bar_relx_um'] is not None for p in parts)
        self.insert1(dict(master, n_rois_total=n_total, issue=None if n_total else 'no ROI with a bar RF center',
                          **summary))
        self.Roi().insert([{**key, **p} for p in parts])
