# Expanded 20-image study

The current report uses 20 images in 16 conservative groups: 16 climbing,
three skiing and one cycling. This is exploratory, not an independent held-out test.
`experiments/manifest_20.csv` is authoritative; its `eval` label selects all images
in the runner and does not imply an unseen evaluation split.

The main foreground ratio is 0.2, exterior radius 16 pixels. Distant background
excludes 32 pixels; boundary width is 8 pixels. Six methods are calibrated using
background reduction only, at 50% and 70%, tolerance +/-5 percentage points.

There are 1453 grid outputs and 240 selections; 237 selections match. Shared
support is 20 images/16 groups at 50% and 17 images/15 groups at 70%. TV-L1 on
Cirque du Soleil and indoor white, and bilateral on Ski 02 miss the stronger target.
Results average within scene and then across scenes. Full-precision CSVs are
provided; published PNGs are clipped and quantized for display.

Four-image diagnostics generate 56 outputs: 24 hard/soft settings, eight
controls, and 24 mask perturbations. Ratios are 0.05/0.2/0.4 at background lambda
0.02. The mask diagnostic uses elliptical 7x7 erosion/dilation and measures
change from each method's own baseline with the original evaluation mask fixed.

Person MAE favors copying; person-gradient reduction measures stylization;
exterior-band reduction measures nearby detail retention. None is a visual
quality score. Shared imperfect masks can conceal missing hair or fingers.
Global smoothing, weighting and compositing serve different editing goals.

`experiments/recorded_run.json` records the original execution hashes and versions.
The original run used a temporary `review/` directory; the release relocates
inputs and analysis scripts to `experiments/` without changing numeric code or
measured outputs. Fresh reproduction uses the existing evaluation runner.
Older nine-image configs and manifests are historical pilot inputs, not the
current report protocol. The original dense-solve validation and basketball
reproduction remain unchanged.
