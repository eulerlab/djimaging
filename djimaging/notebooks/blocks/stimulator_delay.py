# %% [markdown]
# # Stimulator delay check
#
# - `LightArtifactDelay`: stimulator delay of every chirp presentation, measured from the light artifact (line offset
#   and retrace pixels of the raw `.smp` file; method and caveats in `djimaging.utils.light_artifact`). Only measures:
#   the pipeline uses the delay of the assigned `Stimulator` row.
# - A recording is *reliable* if its repetitions agree (no jumps by a projector frame) and the ON and OFF step agree.
# - `estimates()`: one proposed value per `Stimulator` row (median over its experiments) next to the table value.
#   `ok`: at least 3 experiments, interquartile range <= 4 ms. If a value is wrong, correct the `Stimulator` row (or
#   `djimaging/utils/scanm/stimulator_delay.csv` for all projects) and repopulate `Presentation` and downstream.

# %%
LightArtifactDelay().populate(display_progress=True, suppress_errors=True, processes=8)
LightArtifactDelay().to_pandas().groupby('issue', dropna=False).size()

# %%
LightArtifactDelay().estimates().round(1)

# %%
plot_if_data(LightArtifactDelay(), 'plot_timeline')

# %%
# Per experiment (diff_ms = measured - table)
LightArtifactDelay().experiments().round(1)
