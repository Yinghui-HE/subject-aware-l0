# Subject-aware L0 smoothing

Yinghui (Linda) He

Can person and background simplification be controlled separately, and what
costs do protection halos and mask errors introduce?

## View results online

No download or Python setup is needed.

- [Smoothing gallery: 20 photographs, original + six methods](https://yinghui-he.github.io/subject-aware-l0/experiments/gallery/)
- [Pencil-sketch gallery: 37 matched comparison panels](https://yinghui-he.github.io/subject-aware-l0/experiments/sketch_results/gallery/)
- [Read the report PDF](https://yinghui-he.github.io/subject-aware-l0/report/Subject_Aware_L0_Report.pdf)

## Results

- Original 2D L0/FFT implementation: independent dense-solve validation and
  exact 8-bit reproduction of three author-published outputs.
- Six methods on **20 photographs / 16 scene groups**: global L0, hard L0,
  soft L0, composite L0, bilateral, and per-channel TV-L1.
- Main foreground/background ratio **0.2**, exterior halo **16 pixels**.
  Background-only calibration at 50% and 70% reduction; 1,453 parameter outputs,
  240 selections, 237 matched. Equal scene weighting and shared image support.
- Four-scene diagnostics add 56 outputs to examine foreground control and
  synthetic mask erosion/dilation. This is an exploratory study, not an unseen test.
- [Report PDF](report/Subject_Aware_L0_Report.pdf),
  [protocol and limitations](docs/evaluation.md),
  [full numerical summary](experiments/summary_20.csv).

At the 50% target, person gradient reduction is 32.5% (global), 12.4% (hard),
13.2% (soft), and 0% (composite). Near-background reduction is 54.4% (hard),
44.1% (soft), and 28.2% (composite), at similar distant-background reduction.
Weighting offers partial person stylization; soft protection retains extra
nearby texture. Composite copies the person exactly. These are editing tradeoffs,
not an aesthetic ranking. Imperfect masks and the climbing-heavy sample limit conclusions.

![Approved hands and clothing closeups](report/figures/climbing_details.png)
![Indoor and ski details](report/figures/sport_details.png)
![All 20 inputs](report/figures/dataset_20.jpg)

Browse [all 20 seven-column comparisons online](https://yinghui-he.github.io/subject-aware-l0/experiments/gallery/). Examples:

![Whiskey Rail: original and six methods](experiments/gallery/outdoor_whiskey_rail_01.jpg)
![Throng: original and six methods](experiments/gallery/outdoor_throng_01.jpg)
![Stinger Left: original and six methods](experiments/gallery/outdoor_stinger_left_01.jpg)
![Ski: original and six methods](experiments/gallery/ski_01.jpg)

## Pencil-sketch application

The same six smoothing outputs feed one fixed edge detector and seeded tangent-stroke
renderer, following the application idea in Xu et al., Section 4.2. The experiment
covers all 20 images at the 50% target and the 17 common matched images at 70%:
**259 sketches, 777 detector measurements**, with three shared Canny thresholds.

![Sports pencil sketches](report/figures/sketch_comparison.png)
![Sketch action-detail comparison](report/figures/sketch_details.png)

Browse the [37 full comparison panels online](https://yinghui-he.github.io/subject-aware-l0/experiments/sketch_results/gallery/),
or read the [protocol and interpretation](docs/sketch.md) and
[scene-balanced measurements](experiments/sketch_results/summary.csv).
Hard/soft keep more person lines than global L0, while soft also keeps more nearby
background lines across the tested thresholds. Line density is not an aesthetic
score; strong filtering can remove useful anatomy. The selected figures illustrate
both readable simplification and failures, while all eligible images enter the data.

## Install and test

From the repository root, use Python 3.10 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[figures]'
python -m unittest discover -s tests -v
```

The 20 processed inputs, fixed masks, overlays and provenance are in
`data/final/` (nine) and `data/expanded/` (eleven). SAM/checkpoint is unnecessary
for filtering. Original high-resolution photos and regenerated arrays are excluded
from Git. Of 44 eligible candidate frames, these 20 enter the current study.

## Reproduce the current report

Use a fresh output directory; the runner refuses to overwrite incompatible results.
Run from the repository root:

```sh
python scripts/run_paper_reproduction.py
python scripts/run_evaluation.py --manifest experiments/manifest_20.csv --config experiments/config_20.json --split eval --output experiments/results_20
python experiments/analyze.py
python experiments/diagnostics.py
python experiments/figures.py
python experiments/sketch.py
python experiments/sketch_figures.py
```

The runner records input hashes, versions, all grid metrics, matched selections
and full-precision arrays. `--resume` continues an interrupted compatible run.
The `eval` manifest label selects all 20 images; it does not imply unseen data.
Analysis recomputes shared-support, equal-scene summaries; diagnostics use fixed
original evaluation regions. Figures regenerate `report/figures/` and the gallery.
Core numerical code is unchanged from the recorded run. Small platform/version
rounding and runtime differences are possible.

Compile `report/main.tex` with the included ICCV 2017 style using pdfLaTeX twice,
Tectonic, or Overleaf. The checked PDF was compiled on Overleaf. Submit the PDF
with its GitHub hyperlink; the rubric permits this repository instead of a code/data
ZIP. See [submission checklist](TASKS.md).

The older `data/manifest.csv`, `configs/evaluation.json`, and
`scripts/plot_evaluation.py` describe the historical nine-image pilot; use the
commands above for the current report. See [evaluation details](docs/evaluation.md).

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
| `src/subject_aware_l0/sketch.py` | Fixed Canny and seeded tangent-stroke renderer |
| `experiments/sketch.py`, `experiments/sketch_figures.py` | Complete sketch study and report figures |
| `src/subject_aware_l0/metrics.py` | Person, background and boundary proxies |
| `scripts/run_evaluation.py` | Parameter grids, calibration and aggregation |
| `experiments/figures.py` | Current report figures and 20-image gallery |
| `experiments/manifest_20.csv`, `experiments/config_20.json` | Current inputs/groups and protocol |
| `data/final_mask_review.csv` | Mask corrections and limitations |
| `report/main.tex` | Current report source |

Inputs use display RGB in [0,1]. Soft protection tapers outside the person;
inside, both hard and soft use the same lower penalty. Neither forces original
pixel values. Compositing copies the person exactly. The FFT solver uses periodic
boundaries; bilateral uses reflected boundaries; TV-L1 quantizes to uint8 and
processes channels independently. These implementation differences are disclosed.

See [formulas and code](docs/six_methods.md), [paper reproduction](docs/paper_reproduction.md),
and [solver validation](docs/original_l0_validation.md).
