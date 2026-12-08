# Subject-aware L0 smoothing

Yinghui (Linda) He

Research question: at comparable levels of background simplification, can subject protection integrated into L0 optimization preserve athletes, equipment, and nearby contours better than uniform smoothing or post-processing compositing?

## Current status

This repository contains an initial project scaffold. Algorithm interfaces raise `NotImplementedError`; the experiment entry point checks configuration and the data manifest but does not run smoothing or produce experimental results. Prototype algorithms have not yet been migrated or validated, and prototype results have not been copied here.

Project scope: [`docs/proposal_update.md`](docs/proposal_update.md).

## Repository structure

| Path | Purpose |
| --- | --- |
| `docs/proposal_update.md` | Project proposal and experimental scope |
| `configs/development.json` | Draft development parameter sweeps; values are not final |
| `data/manifest.csv` | Image IDs, scenes, splits, masks, and prompt paths |
| `data/raw/` | Original photographs, kept unchanged |
| `data/masks/` | Reviewed, fixed SAM masks |
| `data/prompts/` | SAM prompts, processing resolution, and model metadata |
| `src/subject_aware_l0/l0.py` | Original and spatially weighted L0 smoothing |
| `src/subject_aware_l0/weights.py` | Hard/soft protection maps and local penalty maps |
| `src/subject_aware_l0/baselines.py` | Bilateral filtering, TV-L1, and shared compositing |
| `src/subject_aware_l0/masks.py` | SAM inference; smoothing comparisons reuse fixed masks |
| `src/subject_aware_l0/metrics.py` | Subject deviation, background detail, and boundary diagnostics |
| `scripts/run_experiments.py` | Configuration and manifest checks; execution is pending |
| `outputs/` | Future images, weight maps, configuration snapshots, timings, and metrics |
| `report/outline.md` | Report outline and planned figures |
| `TASKS.md` | Implementation and validation checklist |

Large images, model weights, and generated outputs are excluded from version control by default. Required data will be packaged separately for reproducibility.

## Quick start

Use Python 3.10 or newer. Run from the repository root; the current dry run uses only the standard library:

```sh
python3 scripts/run_experiments.py --dry-run
```

This checks configuration, manifest fields, and scene splits, then prints the plan without processing images. The initial manifest contains only a header, so the expected image count is zero.

Follow `TASKS.md` before enabling experiment execution. Choose parameter rules on development scenes, then save a separate frozen evaluation configuration.

## Data conventions

Each row of `manifest.csv` represents one image:

- `image_id`: unique image identifier.
- `scene_id`: scene or capture session; each scene belongs to exactly one split.
- `split`: `dev` or `eval`.
- `image_path`, `mask_path`, `prompt_path`: paths relative to the repository root.
- `notes`: optional sport category, thin structures, occlusions, or mask failures.

Prepare masks before adding images to the experiment manifest. Masks are reviewed editing inputs, not ground-truth annotations. Prompt metadata must record processing resolution, point/box coordinates, checkpoint identity, and mask review notes.

## Algorithm and experiment conventions

- Core inputs are floating-point display RGB in `[0, 1]`, shaped `H x W x 3`, rather than linear radiance.
- Masks and protection maps align with the processed image; protection is `1` for the subject and `0` for the background.
- Local penalties follow `lambda_bg * (1 - protection) + lambda_fg * protection`.
- L0 returns floating-point results; clip and quantize only when exporting images, retaining numerical diagnostics.
- Record periodic FFT boundaries, beta initialization, continuation schedule, and termination value.
- All methods use the same fixed mask, processing size, and compositing protection map for each image.
- TV-L1 operates independently on RGB channels; its fidelity parameter is not directly comparable to L0 lambda.
- Record and inspect the bilateral filter window together with spatial sigma.
- Select parameter rules on development scenes; compare at similar background simplification and report full tradeoffs.
- Aggregate by scene where possible. Quantitative proxies must be paired with close-up comparisons and failure cases.

## Planned run outputs

Each future run should write `outputs/<run_id>/`, including configuration snapshots, input/mask identifiers, environment details, per-image outputs, weight maps, and `metrics.csv`. Generate figures directly from saved results rather than transcribing metrics manually. Output generation is not implemented yet.
