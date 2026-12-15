# Candidate mask preparation - December 11, 2026

## What ran

- 32 source files mapped to 25 candidate photographed frames. Seven repeated exports
  are recorded in `data/duplicate_exports.json`; source files remain unchanged.
- Candidate scene groups are provisional. All indoor walls share one conservative
  gym/session group to avoid splitting correlated captures later.
- All 25 candidates ran through pretrained SAM ViT-B on CPU. Six received revised
  point prompts, and three of those received an additional attempt. All attempts
  are retained as `outputs/masks_v1`, `masks_v2`, and `masks_v3`.
- The processed input uses the same OpenCV INTER_AREA max-side 640 convention as
  `run_image.py`. Each mask matches its saved processed image exactly.
- Per-image metadata stores source/image/mask hashes, checkpoint SHA-256, prompts,
  dimensions, versions, model score and inference time. No smoothing ran in this step.
- The source pool's original files and prepared PNGs were not modified.

## Review outcome

The large missing hair region in outdoor_throng_02 is recovered with three foreground
points. Hair coverage also improves in outdoor_throng_01. Some indoor masks still absorb
holds/volumes, and several night subjects are too small or occluded for confident
fine boundary review. The live sandstone image keeps v1 because later prompts
lose an arm or shirt regions. Prompt revision is not guaranteed to improve a mask.

`data/mask_review.csv` records the selected *provisional* version for every photo,
including nine flagged candidates. The other 16 received a coarse visual check;
none is declared a ground-truth mask or finalized for evaluation. Fingers, shoes,
contact pixels and small disconnected regions need closer review.

## Next

Resolve mask defects before freezing experiment inputs. Retain difficult cases and
report failures. Use all suitable existing photos for exploratory comparison, then
choose representative report figures including weak/failure examples. Any held-out
assessment needs scene splits and parameter rules frozen before viewing its results;
otherwise describe the work as exploratory rather than held-out evaluation.

After the first smoothing comparison, inspect coverage before requesting more photos:
current material covers indoor/outdoor, forest/sandstone, daylight/night, different
subject scales, unusual poses and bystanders. Additional photos are not required now.
A simple-background or bright, clearly visible small-subject photo may be useful
only if the current batch leaves that comparison unclear.

## Reproduce

The preprocessing runner requires PyTorch and the official Segment Anything package
in addition to the core project's dependencies. Use the locally available official
SAM ViT-B checkpoint; the exact hash is stored in each output's metadata.

```sh
python scripts/prepare_masks.py --checkpoint /path/to/sam_vit_b_01ec64.pth --output outputs/masks_v1
python scripts/prepare_masks.py --candidates data/mask_prompt_revisions.csv --checkpoint /path/to/sam_vit_b_01ec64.pth --output outputs/masks_v2
python scripts/prepare_masks.py --candidates data/mask_prompt_refinements.csv --checkpoint /path/to/sam_vit_b_01ec64.pth --output outputs/masks_v3
```

Output directories must be new. The revision CSVs retain the exact manual prompts.
No training, automatic score-based acceptance, or pixel painting was performed.
