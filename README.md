# Subject-aware L0 smoothing

Yinghui (Linda) He

At comparable background simplification, how much do mask-guided L0 methods
alter the person compared with global filtering and compositing?

## Completed work

- Original 2D L0/FFT implementation, checked by independent dense solves and
  exact 8-bit reproduction of three author-published basketball outputs.
- Six methods: global L0, hard L0, soft L0, composited L0, bilateral, and
  per-channel TV-L1. Optional composited standard filters remain available.
- Nine fixed photographs and reviewed person masks: five climbing, three skiing,
  one mountain biking. Four development and five evaluation images; all skiing
  frames count as one scene group. Earlier climbing images were already explored.
- Background-only calibration at 50% and 70% reduction: 541 core parameter
  outputs, 48 development ablations, 108 selected comparisons; 101 match within
  five percentage points. The report excludes unmatched cases from shared-support
  summaries and does not claim perceptual superiority over compositing.
- 42 passing tests. See [protocol and results](docs/evaluation.md).

## Install and test

From the repository root, use Python 3.10 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[figures]'
python -m unittest discover -s tests -v
```

The nine processed inputs, masks, and provenance are in `data/final/` and are
included in the repository. SAM and its checkpoint are not needed for filtering.
Original high-resolution photos, model weights, and generated experiment outputs
are excluded from Git. The candidate pool contains 44 eligible frames; only the selected
nine are required to reproduce the report.

## Reproduce report results

Use fresh output directories; runs refuse to overwrite existing results.

```sh
python scripts/run_paper_reproduction.py
python scripts/run_evaluation.py --split dev --output outputs/evaluation_dev_calibrated
python scripts/run_evaluation.py --split eval --output outputs/evaluation_eval
python scripts/plot_evaluation.py
```

The grid runs take longer than the tests. `--resume` continues an interrupted run
with unchanged inputs/configuration/code; do not edit frozen input files in place.
The plotting script expects the two output-directory names above. It writes
`report/figures/` and an all-nine-image review gallery at
`outputs/evaluation_review/index.html`. Open the HTML file in a local browser.
Each run records versions, configuration, hashes, all grid metrics, matched CSVs,
scene-balanced summaries, selected PNGs, and full-precision selected arrays.

Compile `report/main.tex` using the included ICCV 2017 style files (pdfLaTeX twice,
or Tectonic). Submit the report PDF, which contains the GitHub hyperlink. A code/data ZIP
is an alternative allowed by the submission instructions. See [submission checklist](TASKS.md).

## Run another photograph

```sh
python scripts/run_image.py --image /path/to/photo.png \
  --mask /path/to/mask.png --output outputs/photo_comparison
```

The default maximum side is 640; the binary mask must match the processed image.
This single-image command uses pilot settings, not the calibrated report protocol.
For SAM preparation/refinement, see [mask preparation](docs/mask_preparation.md)
and [refinement](docs/mask_refinement.md). Masks are editing inputs, not ground truth.
The target is the main person and worn gear, excluding bikes, skis, poles, and
bystanders. Residual boundary uncertainty is documented with every selected mask.

## Adjust person and background smoothing

Edit `lambda_foreground`, `lambda_background`, and `soft_radius_px` in
`configs/manual_l0.json`. Foreground lambda must not exceed background lambda.
A larger lambda penalizes retained gradients more strongly. The soft transition
is outside the person; changing foreground lambda affects hard/soft L0 only.
Use a new output directory for every run.

```sh
python scripts/run_image.py --image data/final/outdoor_whiskey_rail_01/image.png --mask data/final/outdoor_whiskey_rail_01/mask.png --config configs/manual_l0.json --output outputs/manual_whiskey_01
```

Open `outputs/manual_whiskey_01/comparison.png`. These manual settings do not
replace the strength-matched evaluation configuration.

## Code map

| Path | Purpose |
| --- | --- |
| `src/subject_aware_l0/l0.py` | Original and weighted L0, FFT updates |
| `src/subject_aware_l0/weights.py` | Hard/soft protection and penalty maps |
| `src/subject_aware_l0/baselines.py` | Bilateral, TV-L1 and compositing |
| `src/subject_aware_l0/metrics.py` | Person, background and boundary proxies |
| `scripts/run_evaluation.py` | Parameter grids, calibration and aggregation |
| `scripts/plot_evaluation.py` | Report figures and review gallery |
| `data/manifest.csv`, `configs/evaluation.json` | Frozen inputs/splits and protocol |
| `data/final_mask_review.csv` | Mask corrections and limitations |
| `report/main.tex` | Current report source |

Inputs use display RGB in [0,1]. Soft protection tapers outside the person;
inside, both hard and soft use the same lower penalty. Neither forces original
pixel values. Compositing copies the person exactly. The FFT solver uses periodic
boundaries; bilateral uses reflected boundaries; TV-L1 quantizes to uint8 and
processes channels independently. These implementation differences are disclosed.

See [formulas and code](docs/six_methods.md), [paper reproduction](docs/paper_reproduction.md),
and [solver validation](docs/original_l0_validation.md).
