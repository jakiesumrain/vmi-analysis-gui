---
name: tune-ion-clustering
description: Tune LUNA DFSCluster time and space gaps for a Timepix3 ion recording. Review a clean TOF peak and isolated flashes, compare splits and controlled pair merges, and measure how the gaps change the paired GMD2 yield fit.
---

# Tune ion clustering

Use the VMI workbench job tools. Read [the review procedure](references/review.md) before proposing a job. Use `vmi_panel describe` for the live operation schemas. The workbench runs TPX3 Dump, Ion TOF, shot pairing, the sweep, and each diagnostic through its normal approval and job queue.

The goal is to find well-separated raw flash candidates in the target TOF gate, preferably in a sparse recording or in low-GMD2 shots, then use the same hits to compare clustering settings. Judge isolation around each candidate. A fixed square is one way to screen a sparse shot. A crowded shot can still contain isolated local candidates.

1. Identify the recording, trigger edge, timing state, purpose, and TOF gate. Find a matching shot pairing report when the workflow needs GMD2. If choices conflict or are missing, show the evidence you have and ask the user a focused question. Wait for the answer before the affected stage.
2. Open or create an ion dump. If the peak or gate is unclear, run Ion TOF on raw pixel hits and show the spectrum. Ask the user to choose the peak or enter the gate in ns. Keep the approved gate fixed for the comparisons.
3. Choose a raw-hit selection method that fits the recording. For sparse shots, try `ion_clustering_diagnostics` phase `select`. If the whole-shot cut rejects crowded shots, look for locally isolated spots in the low-GMD2 sample using the reviewed analysis described in the reference. Show the gate, candidate positions, selection rules, shot and candidate counts, and the subset whose pixels touch at 1 pixel. Save the selected hits before comparing cluster labels.
4. Use `ion_clustering_sweep` for a time sweep at 1 pixel. Measure splitting with the same candidates at every setting. Use phase `split` for the built-in whole-shot sample or the reviewed analysis for a local sample. Show the split plot and table. Compare 1 and 2 pixels at the chosen time. If the smallest acceptable time gap is unclear, ask the user or propose a wider sweep.
5. Prepare a controlled pair replay from the verified candidates. Use phase `prepare_replay` with a compatible whole-shot sample. For a local sample, use a reviewed analysis that preserves the exact candidate hits and their original cluster memberships. Run the replay at both space gaps with the chosen time and verify the single-flash controls before scoring merges. Show the merge maps. If validation fails, report it before changing the settings or sample.
6. Use phase `yield` on normal-rate data with the same paired shots and verified TOF gate. Show the mean counts and common-sample power-law fits. Give the supported recommendation, its limits, and the links or paths to the intermediate and final results. If a meaningful choice still depends on experimental tolerances or a density scan, explain the trade-off and ask the user.

Use `vmi_panel wait` with each job ID. Use `vmi_panel status` when the job completes.

- For `ion_clustering_diagnostics`, use `vmi_panel measure` to read the results. Show the plots from the Agent workflow card.
- For `analysis_python`, make the script save PNG plots and a CSV or JSON table. Read the table from the output path in `status.files`. Show the plots in chat with the PNG paths from `status.files`. Use Markdown image syntax with the path in angle brackets, such as `![Flash overlay](<path from status>)`.

Explain each result in words. Pause for requested review or an unresolved decision. If a job fails or the user declines it, stop the dependent work. Explain the job status.

Offer settings as a recommendation. Ask separately if the user wants to apply them to a future dump.
