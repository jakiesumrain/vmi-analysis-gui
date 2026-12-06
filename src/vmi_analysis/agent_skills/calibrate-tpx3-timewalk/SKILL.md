---
name: calibrate-tpx3-timewalk
description: Build a master LUNA timewalk lookup table from TPX3 calibration recordings, review the cluster ToT cutoff, and optionally apply timewalk correction to a target recording.
---

# Calibrate TPX3 timewalk

Use the **Dump TPX3** and **Apply timewalk correction** modes in **TPX3 Dump**. Use `vmi_panel describe` for the live schemas. Propose runs through `vmi_panel propose` so the user can review them in the workbench. Use `wait` and `status` on each approved job ID. If a job fails or the user declines it, stop the dependent work and explain the status.

## Build a master calibration

1. Identify the ordered list of candidate calibration recordings and the master HDF5 output path. Confirm that the recordings share the detector, readout, and clustering settings. Use each recording once. Pick uninterrupted recordings for Serval input, where the app cannot detect restarts. Ask a focused question if the paths, recording order, acquisition format, or settings are unclear. Keep clustering and timewalk statistics enabled.
2. Use the supplied cluster ToT cutoff (`options["ctot-cut"]`, in ns). If the user wants help choosing, use an existing statistics file when available. If a new calibration is needed for the review, explain that 500 ns is the panel default and ask the user to agree on a starting cutoff. Review the cutoff before correcting a target.
3. Propose `tpx3_timewalk_calibration` with `recordings`, `output`, `skip_segmented: true`, and the common dump settings. The workflow checks prefixed recordings before approval and skips any recording with more than one acquisition segment. It runs the remaining recordings in order through **Dump TPX3**, using the preceding stage's statistics as the seed. If all recordings are skipped, ask for an uninterrupted recording. After the run, report the master HDF5 and any `skipped_recordings` from job status, including each segment count.

## Review the cluster ToT cutoff

Guide the user to open the master statistics HDF5 in **TPX3 Dump → Inspect HDF5 files**. Ask them to review the **Timewalk matrix** alongside the **Sample count** plot. At a fixed pixel ToT, look across cluster ToT for a range where the timing offset stays stable and there are enough samples. Use **Preview cutoff** to compare the LUT curves, including the +500 ns and +1,000 ns overlays, within the range covered by the stored matrix. Prefer the lowest cutoff that gives a stable correction with enough samples over the pixel ToT range used in the analysis. If the curves disagree or the counts are sparse, discuss the trade-off and ask which cutoff to use. The preview changes only the plots. Use the agreed cutoff in the target dump and correction settings.

## Correct a target

- **Existing target dump.** A target HDF5 can be corrected if it has nonempty `PixelHits`, `Clusters`, and `TimewalkMatrix` datasets. A `.segments.json` collection can be corrected when every segment meets those requirements. Use `tpx3_timewalk` with that input, the agreed `ctot_cut` in ns, and any requested corrected output path.
- **Raw target.** Use `tpx3_dump` with clustering and timewalk statistics enabled. If the user wants to carry forward a calibration, pass its statistics HDF5 as `timewalk`. A compatible segment HDF5 with a timewalk matrix can also serve as a seed. Use its HDF5 path for the seed. Once the target dump finishes, pass its reported collection or standalone HDF5 to `tpx3_timewalk`. If it is unclear whether to use a seed or the target's own statistics, ask the user before proposing the dump.
- **Master and raw target in the same run.** Include `target.input` and `target.dump_output` in `tpx3_timewalk_calibration` after agreeing on the cutoff. Include `target.output` if the user specifies a corrected output path. Use a target that shares no TPX3 files with the calibration recordings.

A seeded target dump adds its own statistics to the master. Explain that the corrected target uses this updated LUT if the choice of calibration matters to the user. Report the actual paths for the uncorrected and corrected target. If the user requests a TOF check, compare the same peak in both outputs with matching Ion TOF settings.
