# First exploratory photograph batch

December 11, 2026: 25 candidate photos in 10 conservative scene/session groups ran
all six core methods with shared illustrative settings. All 150 outputs are finite.
Per-image source/mask metadata, settings, versions, float arrays, PNGs, combined
metrics and a local HTML gallery are saved. The filter operations took about 52
seconds end-to-end on the available environment, including subprocess setup and
exports; this is a pilot runtime, not a benchmark.

## What is verified

- The batch validates selected processed-image and mask hashes before processing.
- The combined CSV has exactly one row per image and method: 25 x 6 = 150.
- Every image retains scene ID, mask review status and notes in its saved run.
- All six arrays per image have finite values. Composite L0 retains input pixels
  exactly inside the supplied mask, as intended.
- The original standard-library manifest dry run still runs without image libraries.
- 36 tests pass, including three new batch bookkeeping/input checks.

## Preliminary visual checks

Throng 02 illustrates that the chosen global L0 strength removes visible hair and
clothing detail, while mask-dependent versions preserve more of that detail.
The bilateral output is visibly milder at its current settings, so these images
cannot establish a method ranking or a matched-strength advantage.

Indoor pink2 shows why mask review matters: small disconnected regions are
protected even though they are background holds. This input remains explicitly
flagged. The displayed score must not be treated as segmentation accuracy.

The batch includes outdoor/indoor, forest/sandstone, daylight/night, subject scale,
occlusion and bystanders. Different poses from a route stay grouped, and all
indoor routes are conservatively grouped together. Additional photos are not
needed for the next step. After strength matching and closer inspection, request
only specific missing cases, such as a clear small subject against a simple
background, if that comparison remains unsupported.

## Limits and next steps

Nine masks are flagged; the other 16 need fine boundary review. No dev/eval split
or final image subset is frozen. Parameters are not strength-matched. These are
exploratory comparisons, not final held-out results. Do not select only favorable
outcomes; report representative weak and failure cases as well.

Next: resolve obvious mask defects, freeze the editing masks for the intended
comparison, then run development-scene parameter sweeps. Match background
simplification before comparing subject change; generate scene summaries and
local visual checks. Keep formal evaluation claims separate from this pilot.

## Reproduce

```sh
python scripts/run_experiments.py --exploratory --output outputs/exploratory_25
```

The output must be a new directory. Defaults are stored in `settings.json`; the
selected mask list is stored in `mask_review_snapshot.csv`. Replaying after mask
review changes requires the saved snapshot and its referenced images/masks:

```sh
python scripts/run_experiments.py --exploratory --review-csv outputs/exploratory_25/mask_review_snapshot.csv --settings outputs/exploratory_25/settings.json --output outputs/exploratory_25_repeat
```

Open `outputs/exploratory_25/index.html` locally for all comparisons. The raw
photo batch is about 1.2 GiB because full float64 arrays are kept; generated
outputs remain excluded from Git. Distribution will be handled with the final
reproducibility materials.
