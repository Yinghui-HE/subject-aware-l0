# Local-crop mask refinement

All nine flagged images were reprocessed using original-resolution subject crops,
with 20% context around the existing prompt box. This changes the segmentation
input only: saved smoothing inputs remain exactly the same processed PNG bytes.
SAM ViT-B and the existing box/point prompts are reused without training.

Masks are mapped back via a source-size canvas and nearest-neighbor resize. Every
attempt records source dimensions, crop coordinates, crop-space prompts, checkpoint
hash, parent metadata hash, package versions and output hashes. The earlier full-frame
attempts remain available. Model scores from different contexts are not accuracy scores.

## Visual inspection

Prefer crop masks provisionally for `outdoor_cirque_du_soleil_01`,
`outdoor_plumbers_crack_03`, and `indoor_pink2_01`. The latter still contains small
background fragments. Retain previous versions for the other six images. In particular,
Plumber's Crack 02 and 04 become visibly worse when cropped, illustrating dependence
on image context. Keep these failures in the record.

Nine images still need fine review/refinement before formal evaluation. No new mask
is declared final, and no held-out split or smoothing experiment has run in this step.
`data/mask_review.csv` points to each current provisional version;
`data/mask_refinement_review.csv` records the decision for all nine crop attempts.

```sh
python scripts/refine_masks.py --checkpoint /path/to/sam_vit_b_01ec64.pth --output outputs/masks_roi
```

The default reads the current review CSV. For exact replay, use the saved parent CSV:

```sh
python scripts/refine_masks.py --reviews outputs/masks_roi/input_mask_review.csv --checkpoint /path/to/sam_vit_b_01ec64.pth --output outputs/masks_roi_repeat
```

The snapshot retains parent paths and its hash is recorded in every result.
