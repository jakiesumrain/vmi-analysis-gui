# Clustering review procedure

## Resolve inputs

- Ask for the ion recording or a matching LUNA dump, the target ion or TOF gate, and which measurement matters. Resolve units before running. Recover the trigger edge and whether time walk was applied from the dump settings or the user.
- Use acquisition-prefixed LUNA dumps with metadata for measured shots. A collection references its own metadata. A standalone HDF5 needs its matching sidecar. Use uncorrected hits for packet replay. If the recording uses a different timing basis, ask which data to use and report any unrun part of the comparison.
- For GMD2, check that the pairing report refers to the same acquisition and that the shift and shift method are known. Follow `shot_pairing` or the alignment review in `ion_dump_to_tof` if the user needs a report. A saved report can be used for ion yield without an electron centroid checkpoint. The report still fixes the complete shot triples.
- If the TOF gate is missing, use `ion_tof` on the matching dump and show the raw-hit spectrum through the Ion TOF result. Ask before using a candidate gate. Two overlapping or weak peaks require review even when the spectrum has an obvious global maximum.

## Sample and sweep

- Use phase `select` with `dump`, `gate_ns`, `reference` and optional `metadata`. For low-GMD2 selection supply `pairing`. Show the defaults of the lowest quarter of paired GMD2, a 4-pixel radius along either detector axis, and a guard of 3 extra pixels and 200 ns. Use all shots only when the user identifies a sparse recording or asks for a broader sample. Report the number of shots after each cut and show `peak.png` and `flashes.png`.
- The sample is selected from raw hits before comparing cluster labels. The highest-ToT hit marks the spot. At least two distinct pixels must lie within the gate. Nearby hits outside the gate exclude the candidate. The plots show candidate flashes. Two nearby ions can pass the selection rules.
- If suitable existing sweeps are available, reuse the exact dump paths and settings. Otherwise propose `ion_clustering_sweep` with the raw input, `gaps_ns` and `space_gaps_px`. A first sweep can use 50, 100, 150, 200 and 250 ns at 1 pixel. Keep common layout and trigger options fixed. Include the original setting if the user wants to compare it directly.
- Phase `split` takes `sample` and `arms`. An arm has `dump`, `time_ns`, `space_px`, and `metadata` if applicable. Use the time-sweep plot for spots whose hit pixels already touch. Also report results for all candidates and any clusters linked to hits outside the selected spot. A flat curve supported by very few connected candidates is weak evidence. Ask before choosing a gap if the data or the acceptance limit is unclear.

## Replay and compare at the usual ion rate

- Prepare pairs with `sample` and the 1-pixel and 2-pixel arms from the *sample acquisition* at a single chosen time gap. Reuse the returned `replay.tpx3` and `expected.npz` together. For the replay sweep use `prefixed=false`, `space_gaps_px=[1,2]`, `options={"layout":"single","tof-tdc-reference":"TDC1Rising"}` and the same chosen time gap. The replay stream has synthetic triggers and does not have acquisition metadata. Score it with phase `score_replay` and the two standalone replay HDF5 files.
- Use the merge maps to compare any mixed cluster and full merges. A mixed cluster contains hits from both flashes. A full merge puts every hit from a pair into one cluster. The score verifies the original groupings for replayed single flashes. The rates apply at the tested distances and time offsets. The test uses the hits already recorded by the detector.
- For phase `yield`, use the *usual ion-rate acquisition*. If selection used a separate sparse recording, dump the usual-rate recording at both gaps and use its own pairing report. The phase takes `pairing`, `gate_ns`, `reference` and `arms`. The analysis checks that the same shots, GMD2 and gated raw hit counts occur in every arm. It includes zero-ion shots in the means and uses the same subset with positive GMD2 and positive cluster counts for both log fits. Report the change in the exponent and the count totals.
- For a density scan, verify the density values and common detector settings. Run phase `yield` once per density with its matching pairing report and the same narrow `gmd2_range_na`. Use the same physical TOF peak. Divide each mean count by that run's density and compare the ratios for both space gaps. Check that the TOF peak shape and ion image stay stable. A single recording supports a provisional choice for similar conditions. Pair replay measures conditional merging.

## Save the evidence

List the run and plot paths, gate, trigger, paired-shot denominator, sample criteria, sweep settings, replay grid and seed, totals, and fit sample size. Ask for the user's priorities if keeping single flashes together and keeping nearby ions separate favor different settings.

The supplied `scripts/review.py` is a reference entry point for running a recorded diagnostic summary with the installed VMI package. It calls the same code as the workbench operation. Use the approved panel jobs in the built-in Agent.
