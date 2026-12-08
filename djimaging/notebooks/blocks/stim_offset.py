# %% [markdown]
# # Stimulus center offset check
#
# If the RFs sit on their ROIs on average, the mean RF - ROI offset over many ROIs is the error of the assumed stimulus
# center (field center plus `Stimulator.offset_relx_um` / `offset_rely_um`). Two independent RF estimates (method and
# caveats in `djimaging.utils.stim_offset`):
#
# - `NoiseStimOffset`: mean RF - ROI offset per noise presentation, from `RfRoiOffset`.
# - `MbStimOffset`: RF centers from the moving bar response timing per ROI (`MbStimOffset.Roi`) and their mean RF - ROI
#   offset per moving bar presentation. Needs known field directions (`MbDirectionMap`).
#
# Only logs: the pipeline keeps using the offsets of the assigned `Stimulator` row. `estimates()`: one proposed offset
# per `Stimulator` row, mean +- SEM over presentations. `ok`: at least 10 presentations and a mean more than 3 SEM
# from zero. If an offset is wrong, correct the `Stimulator` row and repopulate `RfRoiOffset`.

# %%
NoiseStimOffset().populate(display_progress=True, processes=20)
NoiseStimOffset().estimates().round(1)

# %%
plot_if_data(NoiseStimOffset(), 'plot_estimates')

# %%
MbStimOffset().populate(display_progress=True, processes=20)
MbStimOffset().estimates().round(1)

# %%
plot_if_data(MbStimOffset(), 'plot_estimates')
