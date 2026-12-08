# Implementation plan

All items are initially incomplete. Prototype execution does not count as validated implementation.

## 1. Data and scope

- [ ] Select approximately 15–25 photographs with varied scenes; report any shortfall.
- [ ] Split by scene/session into development and evaluation sets and fill in the manifest.
- [ ] Save and review SAM masks, prompts, and corresponding processing resolutions.
- [ ] Flag hands, feet, equipment, contact points, and mask failures.

## 2. Original L0

- [ ] Implement and check `l0.py` against the paper and reference implementation.
- [ ] Check constant preservation, zero-penalty identity, and scalar/constant-map equivalence.
- [ ] Verify gradient directions, joint RGB thresholding, FFT updates, and the beta schedule.
- [ ] Reproduce representative results and record reference sources and parameters.
- [ ] Inspect image-border effects from periodic boundaries.

## 3. Extension and baselines

- [ ] Implement hard/soft weight maps and export them for inspection.
- [ ] Implement spatially weighted L0 and verify consistency with global L0.
- [ ] Implement compositing of the original subject with a global L0 background.
- [ ] Implement bilateral filtering and TV-L1 applied independently to RGB channels.
- [ ] Apply the same compositing policy to standard filters.
- [ ] Optional: establish that a boundary protection band differs meaningfully from the soft map before including it.

## 4. Experiments

- [ ] Connect the execution entry point; save images, weight maps, configurations, input identifiers, and run metadata.
- [ ] Sweep background lambda, foreground lambda, and transition width on development scenes.
- [ ] Define reasonable parameter sweeps for standard filters.
- [ ] Implement subject deviation, background detail, and boundary diagnostics.
- [ ] Define background-strength matching without selecting parameters by subjective evaluation-set appearance.
- [ ] Freeze the final configuration before running evaluation scenes.
- [ ] Aggregate by scene rather than treating similar photographs as independent evidence.

## 5. Figures, report, and reproducibility

- [ ] Generate tradeoff plots, summary tables, full-image/close-up comparisons, and failure cases.
- [ ] Complete the report using `report/outline.md` without presuming the extension wins.
- [ ] Record actual dependency versions, checkpoints, and reproduction commands.
- [ ] Regenerate key results from packaged inputs and check the release files.

The proposal defines the core scope. Sketch generation, video, pose estimation, and automatic parameter selection are outside this phase.
