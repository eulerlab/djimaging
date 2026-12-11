"""
Stimulator delay measured from the light artifact of chirp presentations, to check `Stimulator.stimulator_delay_ms`.

Method, validation and caveats: `djimaging.utils.light_artifact`. The table only measures; the delay used by the
pipeline stays the one of the assigned `Stimulator` row. `estimates()` proposes one value per stimulator from the
reliable recordings of its experiments.

Example usage:

@schema
class LightArtifactDelay(stimulator.LightArtifactDelayTemplate):
    presentation_table = Presentation
    stimulus_table = Stimulus
    experiment_stimulator_table = ExperimentStimulator

LightArtifactDelay().populate(display_progress=True, processes=8)
LightArtifactDelay().estimates()  # one row per Stimulator: table value, measured median, proposed value, ok
LightArtifactDelay().plot_timeline()
"""
from __future__ import annotations

from abc import abstractmethod

import datajoint as dj
import numpy as np
import pandas as pd

from djimaging.utils import light_artifact
from djimaging.utils.dj_storage import local_path, relative_store_path


class LightArtifactDelayTemplate(dj.Computed):
    database = ""
    _stim_family = 'chirp'
    _ntrigger_rep = 2  # full-field and local chirp: trigger 1 at the start, trigger 2 at the OFF step

    @property
    def definition(self):
        definition = """
        # Stimulator delay measured from the light artifact (line offset and retrace pixels) of a chirp recording
        -> self.presentation_table
        -> self.experiment_stimulator_table
        ---
        raw_file = null        : varchar(1023)  # measured .smp file, relative to the store of pres_data_file
        n_reps                 : int16          # chirp repetitions with both steps recorded
        n_reps_used            : int16          # of them with clear steps
        lat_off_ms = null      : float32        # delay at the OFF step: light OFF edge - trigger 2, median over reps
        lat_on_ms = null       : float32        # delay at the ON step (cross-check), median over reps
        lat_off_range_ms = null : float32       # spread of lat_off_ms over reps; large: jumps by projector frames
        frame_ms = null        : float32        # projector frame duration from the trigger interval (300 frames)
        snr_off = null         : float32        # OFF step size / SD of the dark level
        reliable               : bool           # repetitions and ON/OFF step agree; used for the estimates
        issue = null           : varchar(255)   # why not reliable
        """
        return definition

    @property
    @abstractmethod
    def presentation_table(self):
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
    def userinfo_table(self):
        """For `raw_data_dir`: where the .smp file of an .h5 presentation file is."""
        return self.presentation_table.field_table.userinfo_table

    @property
    def key_source(self):
        try:
            stimuli = self.stimulus_table & dict(stim_family=self._stim_family, ntrigger_rep=self._ntrigger_rep)
            return (self.presentation_table & stimuli).proj() * self.experiment_stimulator_table.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key):
        store = self.presentation_table._filepath_store
        pres_file = (self.presentation_table & key).fetch1('pres_data_file')
        raw_data_dir = (self.userinfo_table & key).fetch1('raw_data_dir')
        with local_path(pres_file, store) as pres_path:
            raw_path = light_artifact.raw_file_of(pres_path, raw_data_dir)
            if raw_path is None:
                row = dict(n_reps=0, n_reps_used=0, reliable=False, issue='no raw .smp file')
            else:
                res = light_artifact.measure_file(raw_path)
                row = {k: res[k] for k in ['n_reps', 'n_reps_used', 'lat_off_ms', 'lat_on_ms', 'lat_off_range_ms',
                                           'frame_ms', 'snr_off', 'reliable', 'issue']}
                row['raw_file'] = self._store_path(raw_path, store)
        row = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()}
        if row.get('issue'):
            row['issue'] = row['issue'][:255]
        self.insert1(dict(**key, **row))

    @staticmethod
    def _store_path(path, store) -> str:
        """Path relative to the store (as pres_data_file), else the absolute path. The store must be given."""
        if store is None:  # relative_store_path would silently use the default store
            raise ValueError('LightArtifactDelay needs a Presentation table with a file store (_filepath_store)')
        try:
            return relative_store_path(path, store)
        except (ValueError, KeyError, dj.DataJointError):
            return str(path)

    # ------------------------------------------------------------------------------------------------------------------
    def files(self) -> pd.DataFrame:
        """One row per measured presentation with the assigned stimulator and its table delay."""
        stimulator_table = self.experiment_stimulator_table.stimulator_table
        # proj first: ExperimentStimulator and Stimulator both have a non-key `confidence`.
        # Keep the non-key stimulator_id, else the join pairs each experiment with every Stimulator.
        assigned = (self.experiment_stimulator_table.proj('stimulator_id')
                    * stimulator_table.proj('stimulator_delay_ms', 'setupid'))
        return (self * assigned).to_pandas().reset_index()

    def experiments(self) -> pd.DataFrame:
        """Per experiment: median delay over its reliable recordings, next to the table value (`diff_ms`)."""
        df = self.files()
        if len(df) == 0:
            return df
        exp_pk = list(self.experiment_stimulator_table.experiment_table.primary_key)
        return light_artifact.experiment_delays(df, exp_pk).sort_values(['setupid', 'date']).reset_index(drop=True)

    def estimates(self, min_experiments: int = 3, max_iqr_ms: float = 4.) -> pd.DataFrame:
        """One row per Stimulator: table value, measured median (reliable recordings), proposed value and `ok`."""
        df_exp = self.experiments()
        if len(df_exp) == 0:
            return df_exp
        return light_artifact.stimulator_estimates(df_exp, min_experiments=min_experiments, max_iqr_ms=max_iqr_ms)

    def plot_timeline(self):
        """Per setup: measured delay per recording and experiment over time, with the table and proposed values."""
        import matplotlib.pyplot as plt
        df_files, df_exp = self.files(), self.experiments()
        if len(df_exp) == 0:
            return None
        df_est = light_artifact.stimulator_estimates(df_exp)
        setups = sorted(df_exp.setupid.dropna().unique())
        fig, axs = plt.subplots(len(setups), 1, figsize=(14, 3 * len(setups)), squeeze=False)
        for ax, setupid in zip(axs[:, 0], setups):
            f = df_files[df_files.setupid == setupid]
            d = df_exp[df_exp.setupid == setupid]
            ax.plot(pd.to_datetime(f[~f.reliable.astype(bool)].date), f[~f.reliable.astype(bool)].lat_off_ms, 'x',
                    c='gray', alpha=0.5, label='recording, not reliable')
            ax.plot(pd.to_datetime(f[f.reliable.astype(bool)].date), f[f.reliable.astype(bool)].lat_off_ms, '.',
                    c='C0', alpha=0.4, label='recording, reliable')
            ax.plot(pd.to_datetime(d.date), d.lat_off_ms, 'o', c='C0', mfc='none', label='experiment')
            for _, p in df_est[df_est.setupid == setupid].iterrows():
                x0, x1 = pd.Timestamp(p.first_date), pd.Timestamp(p.last_date) + pd.Timedelta(days=10)
                ax.hlines(p.table_ms, x0, x1, colors='C3', lw=3, label='Stimulator table')
                if np.isfinite(p.proposed_ms):
                    ax.hlines(p.proposed_ms, x0, x1, colors='C2', lw=2, ls='--', label='proposed (median)')
                ax.text(x0, p.table_ms, f" {p.stimulator_id}", fontsize=7, va='bottom', c='C3')
            ax.set(ylabel='delay [ms]', title=f'setup {setupid}: measured (OFF step) vs. Stimulator table')
        handles, labels = axs[0, 0].get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        axs[0, 0].legend(by_label.values(), by_label.keys(), fontsize=7, ncol=4)
        plt.tight_layout()
        return fig
