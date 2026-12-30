# Agent-native design

VMI Analysis is a scientific workbench for electron and ion velocity-map imaging. A user can configure a panel directly or ask the embedded Agent to prepare an analysis. Both entry points use the same scientific implementation for the operations they share. Manual operation stays available in every deployment.

## Design rules

1. **The panel owns its scientific capability.** Keep input validation, resolved settings, units, command construction, and artifact declarations with the panel. An Agent operation describes and adapts that capability. Extend the panel when the science changes.
2. **Prepare before executing.** Show the resolved inputs, settings, and outputs for a registered Agent proposal. The user can decline or approve. When an operation depends on a plot, keep its source run and selection tied to the originating view and apply edits through the panel's validation.
3. **Share the job and the result.** Registered batch operations use the common queue, file reservations, cancellation, and result views. An adopted Agent run fills the originating panel from its submitted settings. Later manual edits retain priority.
4. **Choose evidence for the question.** A screenshot supports visual interpretation. A registered measurement reads the completed run's data for exact numbers. A live inspection reads a snapshot from the originating tab. Describe the evidence and its limits.
5. **Review new analysis as code.** A user can review and run a Python script, inspect its records and artifacts, and save a declarative form for reuse in the workspace. A permanent built-in panel goes through ordinary repository review.
6. **Make authority explicit.** Account ownership, approved operations, and process isolation address different parts of the design. The Agent's shell and file tools run with the authority of its session. Standard panel jobs and reviewed Python runs have their own execution policies. The deployment guide defines the three modes and their trust assumptions.

## Agent capabilities

The table describes the registered actions in the current application. The Agent can discover their inputs through `vmi_panel describe`. A registration covers the listed action. Each panel may have additional manual controls.

For [simultaneous PES fits](manual.pdf#nameddest=subsubsection.5.9.3), specify `max_order` and `order_limits` separately. The first selects the available even components up to the requested order. The second takes a comma-separated list of even limits, one per peak in increasing energy order. An empty string lets each peak use all selected orders. Check the energy fit centers and any selected fit file before retrying an ambiguous fit.

| Panel | Operation ID | Agent capability |
| --- | --- | --- |
| GMD Map | `gmd_map` | Prepare the timestamp-based GMD map. |
| Movie | `movie` | Prepare a frame preview or export. |
| Dark Frame | `dark_frame` | Prepare a mean or median dark frame. |
| Accumulate | `accumulate` | Prepare image accumulation. |
| Centroiding | `centroiding` | Prepare PicassoSR or HGCM localization and spectrum processing, including the Abel center, quadrant, and symmetry settings. Shared HGCM uses the administrator's configured checkout. |
| Binning | `binning` | Prepare GMD-weighted binning. |
| Trig Calibration | `trig_calibration_fit` | Review and fit a selected ring from the panel's **Ask Agent** control. Inspect the fit before choosing **Accept ring** in the panel. |
| Circularize | `circularize`, `circularize_checkpoint` | Correct an image, or export measured or circularized centroids with a shot roster and an integer histogram. |
| PES (PyAbel) | `pes`, `pes_fit`, `pes_shot_bootstrap` | Generate spectra and anisotropy from VMI images or a corrected checkpoint. Measure a uniform-grid bin, review a peak fit from **Ask Agent**, or bootstrap a completed checkpoint spectrum. With β enabled, use fixed windows with direct slice bins or supply peaks and a region for `method=joint` to refit shared shapes and independent Legendre backgrounds on each draw. Set `nonnegative=true` to constrain each fitted peak's angular intensity on a 0.25° grid. |
| PES → PBASEX | `pes_julia`, `pes_julia_fit`, `pes_julia_uncertainties`, `pes_julia_block_length` | Generate a native spectrum from selected detector quadrants, fit peaks and estimate yield, β and angular errors. Use fixed windows with direct slice bins, or choose `mode=shots` and `method=joint` to bootstrap simultaneous component fits from the saved or current fit. Set `nonnegative=true` to constrain each fitted peak's angular intensity on a 0.25° grid. Block-length diagnostics use fixed windows. Both methods inherit the fit's detector quadrants. Shared pBASEX uses the administrator's prepared Julia environment. |
| TPX3 Dump | `tpx3_dump`, `tpx3_timewalk`, `tpx3_timewalk_calibration` | Prepare a LUNA dump, correct a dump or collection, or build or extend a master timewalk calibration from ordered recordings and optionally correct a separate target. |
| TPX3 Dump (tune ion clustering) | `ion_clustering_sweep`, `ion_clustering_diagnostics` | Review a raw TOF gate and flash sample, run LUNA at several gaps, score pair replays, and compare paired-shot yield. Each diagnostic plot appears in its Agent workflow card. |
| Ion TOF | `ion_tof`, `ion_tof_gate`, `ion_tof_fit` | Prepare spectra, GMD2 gating with optional per-shot weighting, and Gaussian fits. Inspect linked completed spectra and saved fits through registered measurements. |
| Ion–Electron Shot Pairing | `shot_pairing` | Match ion and electron timestamps for one delay. Set `gmd_shift` and optionally `gmd_shift_by`, which defaults to ion frame numbers. Use `tof_gate_job_id` to reuse a shift from the same acquisition and count by saved ion row, as Ion TOF does. Read the counts, shift, and counting method with `measure` and empty parameters. |
| TOF–Electron Covariance | `tof_energy_covariance` | Prepare a paired delay scan and generate a TOF × electron energy map for each delay. Shared jobs use the host's native LUNA and the managed checkout when Julia pBASEX is selected. Get the HDF5 files with `status`. Use `measure` with empty parameters to list delays and matched-shot counts, or specify `delay_mm`, `controls` (`gmd` or `gmd_4d`), `tof_ns`, and `energy_ev` to read a cell and its bootstrap uncertainty. |
| Ion momenta | `ion_momenta`, `ion_momenta_gate`, `ion_momenta_fit`, `ion_momenta_species`, `ion_momenta_reconstruct` | Prepare linked histograms, then review position and TOF gates, Gaussian fits, species assignments, and momentum reconstruction in the originating result view. |
| Ion Pipeline | `ion_pipeline` | Prepare the delay-scan yield analysis with optional scan-wide GMD2 weighting. |
| Live TPX3 | `live_tpx3`, `live_tpx3_control` | Inspect the preview and review start, stop, or reset in the originating tab. |

The **TPX3 Dump → Ion TOF** workflow (`ion_dump_to_tof`) passes the exact planned output to the TOF stage and can pause for a GMD2 alignment decision. **Analysis runs** (`analysis_python`) supports reviewed scripts and saved analysis forms. The **Ion → Fallback** tools remain manual. Access by external agents through MCP or a general Agent CLI is deferred. Scientific CLI modules remain available.

Centroiding proposals default to Standard PicassoSR. On a shared server,
use `/workspace` or `/datasets` paths. TOF–Electron Covariance defaults to
Standard PicassoSR. Set
`centroid_backend` to `hgcm` to use the HGCM settings saved in Centroiding.
The proposal shows the selected backend.
[Centroiding in the user manual](manual.pdf#nameddest=subsection.5.5)

`circularize_checkpoint` takes a raw Centroiding checkpoint path or a completed
Centroiding job ID. It requires the histogram shape, center, and both output
paths. Set `coordinate_correction` to `none` to keep measured coordinates
without a calibration file. With `circularize`, the default, the operation uses
the same radial continuation and optional radial reassignment as image correction. The HDF5 output includes
successfully processed zero-hit shots. The NumPy output contains unweighted
integer counts. See [Circularize in the user manual](manual.pdf).

Ion momenta reconstruction requires detector geometry, zero-momentum TOF,
and species-specific polynomial coefficients b0–b7 and c0–c5. The
coefficients use detector offsets in mm and the time offset (t − t₀) in µs.

## Bundled skills

Connect a model provider before sending a skill command. You can send the
full `/skill:<name>` command as the first message. The `/skill` suggestions
appear after the first message starts Pi, the Agent runtime.

### VMI scan reports

Use `/skill:vmi-scan-report` in local or [sandboxed shared mode](shared-server.md#choose-a-mode).
Include the command and request in one message. Give paths that the Agent
can read. Keep real measurements and reports in the authorized workspace.
Use a model endpoint approved for the information in the chat.

**Start with recordings.** Specify the scan folders, detectors, scan
variable and units. Give any calibration, masks, exclusions and reference
settings. For example, if you have synthetic data in your workspace, send

> /skill:vmi-scan-report Compare the synthetic scans in example-a and
> example-b at their common stage positions. Show the momentum images,
> spectra, raw and adjusted yields, and electron–ion correlations.
> Include the uncertainties and save the numerical results.

Review the proposed panel settings and Python source before approval.
The Agent can resume from verified results. A full report can include
peak fits, angular distributions, sideband checks and above-threshold
ionization tests where the data support them. A single recording supports
within-run checks. A missing ion channel rules out electron–ion statistics
but still permits an electron spectrum.

**Check the sample behind each result.** Keep valid zero counts. Record
unmatched shots separately. Use the same resampled camera blocks across
signals within an acquisition when estimating a difference.

| Question | Calculation | What to check |
|---|---|---|
| How does the mean yield change across settings? | Average the means of fixed GMD2 current bins with equal weights. Also show the measured mean. | Use the same bin edges at each setting. Check the number of paired shots in each bin and the number of valid resamples. If any bin lacks enough pairs at a setting, leave its adjusted mean blank. |
| What yield would we expect at one current? | Interpolate between nearby group means. Compare with a straight-line fit. | Use a reference within the measured range that the group means bracket. A negative count prediction flags a poor model. A background-subtracted area can be negative. |
| Do the two signals vary together at one setting? | Use all complete pairs. Group shots by current, subtract each group's means and compare the two residuals per shot. | Keep current cuts fixed while resampling. Compare partial covariance and unitless correlation under alternative controls. Count sign changes separately from cases with intervals on opposite sides of zero. |

**Convert a verified report.** Supply the report and the corresponding
figure and table archive. For example, send

> /skill:vmi-scan-report Turn the synthetic report in example-report.pdf
> and its example-data.zip archive into a new PowerPoint. Keep every plot
> in order. Use editable tables and put the full explanations in speaker
> notes. Explain the apparatus for a reader new to the experiment.

Keep the original report. Verify the figure order, units, uncertainty
intervals and table values against the sources. If the selection changes,
recalculate affected comparisons, references and totals before assembly.
In **Agent → Analysis runs**, open the assembly run for `report.pptx` and
`slide_index.json`. The index links slide numbers to plot files and their
SHA-256 hashes. Look in the packaging run for the numerical archive.

See the [manual walkthrough](manual.pdf#nameddest=subsection.3.12),
[analysis and support checks](../src/vmi_analysis/agent_skills/vmi-scan-report/references/analysis.md)
and [slide and archive guide](../src/vmi_analysis/agent_skills/vmi-scan-report/references/presentation.md).

### TPX3 clustering and timewalk

In **TPX3 Dump**, click **Ask Agent to tune clustering** to start
`/skill:tune-ion-clustering` with the selected input and timing settings.
Review the raw TOF gate and sample flashes before the sweep. The Agent uses
the same sample to compare split rates and controlled pair merges. It can
then compare fits of ion yield against GMD2 on the same paired shots.

Send `/skill:calibrate-tpx3-timewalk` to build a master timewalk calibration
or correct a target recording. Give the calibration files or folders in
order. Each calibration folder can contain many TPX3 files directly inside
it. The skill guides you through the TPX3 Dump plots if you need to choose a
cluster ToT cutoff.

The skill uses `tpx3_timewalk_calibration` to process the recordings in the
requested order and write the master HDF5 to the chosen path. Before approval,
it checks prefixed calibration recordings for restarts. If skipping is on, it
lists skipped recordings and requires at least one uninterrupted recording.
If skipping is off, any restart stops preflight. It uses the same
dump options for each recording. The review shows the seed and output for each
stage. An optional target is dumped with the master as its seed and corrected
using the LUT in that target dump, which includes the target's statistics.
Individual calibration stages reopen in **Dump TPX3**, where you can inspect
their output. Segmented targets are corrected one segment at a time. The
**Use latest dump from TPX3 Dump** shortcuts select science dumps or corrected
targets.

To authorize one seeded calibration in advance, choose **Run after preflight**
in Agent chat. Supply the recording roots, seed, and master output. Check the
calibration settings and select **Authorize and send**. The proposal must cover
every TPX3 recording in the selected folders and their subfolders. The workbench
queues a complete, matching proposal after preflight and reports skipped recordings. Replacing
existing files in the batch requires the replacement option. A proposal outside
the authorized scope opens the ordinary review.

![Run after preflight dialog with example recording folders, master paths, and calibration settings](assets/agent-timewalk-authorization.png)

## Review and inspect a run

The Agent presents an Ion TOF proposal. The user can check the input, trigger, bin width, and output before submitting.

Workflow results stay in the chat in time order. A later approval appears
after earlier results. Expand **Workflow console** on a result card to read
the log. The console starts collapsed in Agent chat.

![Agent proposal for a raw-pixel Ion TOF run, showing resolved settings and approval controls](assets/agent-approval.jpg)

After approval, Ion TOF shows the submitted settings and spectrum. These screenshots use synthetic data, shortened display paths, and omit the local console command.

![Ion TOF workbench showing the approved settings and the resulting two-peak spectrum](assets/ion-tof-workbench.jpg)

## Related references

- [Architecture and state ownership](architecture.md)
- [Contributor playbook](panel-development.md)
- [Workbench design](DESIGN.md)
- [Deployment and isolation](shared-server.md)
- [Delivery record and remaining work](agent-first-overhaul-plan.md)
