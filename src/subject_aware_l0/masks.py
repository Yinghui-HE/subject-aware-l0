"""Prompted SAM inference; all masks need visual review before evaluation."""

import numpy as np


def generate_mask(image, *, prompts, checkpoint=None, predictor=None):
    """Return a binary mask and model score for pixel-coordinate prompts.

    Reuse a predictor for batches. The score estimates model confidence;
    it is not a measurement against a ground-truth mask.
    """
    # SAM expects uint8 RGB in [0, 255]; the L0 solver uses floats in [0, 1].
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('SAM input must be H x W x 3 uint8 RGB.')
    height, width = image.shape[:2]
    # Box format: [left, top, right, bottom] in input-image pixel coordinates.
    box = np.asarray(prompts['box_xyxy'], dtype=np.float32)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError('Box must contain four finite pixel coordinates.')
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError('Box must lie within the processed image.')
    # Optional points supplement the box: 1 marks foreground, 0 marks background.
    points = np.asarray(prompts.get('points_xy', []), dtype=np.float32).reshape(-1, 2)
    labels = np.asarray(prompts.get('point_labels', []), dtype=np.int32)
    if labels.shape != (len(points),) or not np.isin(labels, [0, 1]).all():
        raise ValueError('Each point needs a foreground (1) or background (0) label.')
    if len(points) and (not np.isfinite(points).all() or np.any(points < 0)
                        or np.any(points >= [width, height])):
        raise ValueError('Points must lie within the processed image.')
    # Batch callers reuse a loaded predictor to avoid loading weights per image.
    if predictor is None:
        if checkpoint is None:
            raise ValueError('Provide a checkpoint or a loaded predictor.')
        from segment_anything import SamPredictor, sam_model_registry
        predictor = SamPredictor(sam_model_registry['vit_b'](checkpoint=str(checkpoint)))
    # Cache image features before decoding the box and point prompts into a mask.
    predictor.set_image(image)
    # Request one mask; the unused third output contains low-resolution logits.
    masks, scores, _ = predictor.predict(
        box=box, point_coords=points if len(points) else None,
        point_labels=labels if len(points) else None, multimask_output=False)
    # The score predicts mask quality; it is not accuracy measured against ground truth.
    return masks[0].astype(bool), float(scores[0])
