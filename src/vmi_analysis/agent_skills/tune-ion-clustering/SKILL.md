---
name: tune-ion-clustering
description: Tune LUNA DFSCluster time and space gaps for a Timepix3 ion recording. Review a clean TOF peak and isolated flashes, compare splits and controlled pair merges, and measure how the gaps change the paired GMD2 yield fit.
---

# Tune ion clustering

Use the VMI workbench job tools. Read [the review procedure](references/review.md) before proposing a job. Use `vmi_panel describe` for the live operation schemas. The workbench runs TPX3 Dump, Ion TOF, shot pairing, the sweep, and each diagnostic through its normal approval and job queue.

1. Identify the recording, trigger edge, timing state, purpose, and TOF gate. Find a matching shot pairing report when the workflow needs GMD2. If choices conflict or are missing, show the evidence you have and ask the user a focused question. Wait for the answer before the affected stage.
2. Open or create an ion dump. If the peak or gate is unclear, run Ion TOF on raw pixel hits and show the spectrum. Ask the user to choose the peak or enter the gate in ns. Keep the approved gate fixed for the comparisons.
3. Use `ion_clustering_diagnostics` with phase `select`. Show the gate and flash plots, selection rules, candidate count, and count of candidates that touch at 1 pixel. Use a sparse recording if the user has one. Otherwise use a low-GMD2 sample and label it as candidates. Ask what to change if the selection is doubtful. Keep the saved `sample.npz` for later phases.
4. Use `ion_clustering_sweep` for a time sweep at 1 pixel, then `ion_clustering_diagnostics` phase `split` on the same sample. Show the split plot and table. If the smallest acceptable time gap is unclear, ask the user to choose or propose a wider sweep. Compare 1 and 2 pixels at the chosen time and show the split counts for both.
5. Prepare a controlled pair replay with phase `prepare_replay`. Run the prepared raw TPX3 stream through the sweep at both space gaps with the chosen time. Score both arms with phase `score_replay`. Show the merge maps and report the verified single-flash controls. If a validation fails, report the failure and ask before changing the settings or sample.
6. Use phase `yield` on normal-rate data with the same paired shots and verified TOF gate. Show the mean counts and common-sample power-law fits. Give the supported recommendation, its limits, and the links or paths to the intermediate and final results. If a meaningful choice still depends on experimental tolerances or a density scan, explain the trade-off and ask the user.

After each diagnostic call `vmi_panel wait`, then `status` and `measure` on the returned job ID. The workbench shows the completed plots in the Agent workflow card. Point the user to the plot and give its result in words. Pause for requested review or an unresolved decision. If a job fails or is declined, stop the dependent work and explain its status.

Offer settings as a recommendation. Ask separately if the user wants to apply them to a future dump.
