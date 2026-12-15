"""Complementary proxies, not ground-truth editing quality scores."""

import cv2
import numpy as np

from ._validation import binary_mask, positive, rgb_image


def _distance(region):
    return cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2,
                                 cv2.DIST_MASK_PRECISE).astype(np.float64)


def _region_errors(original, output, region):
    count = int(region.sum())
    if count == 0:
        return {"pixels": 0, "mae": None, "rmse": None, "max_abs": None}
    difference = output[region] - original[region]
    return {"pixels": count, "mae": float(np.abs(difference).mean()),
            "rmse": float(np.sqrt(np.mean(difference ** 2))),
            "max_abs": float(np.max(np.abs(difference)))}


def _edge_magnitudes(image, region):
    # Each edge is included only when BOTH endpoints are in the region.
    # Evaluation excludes wrap-around edges even though L0 uses periodic FFTs.
    horizontal = np.linalg.norm(np.diff(image, axis=1), axis=2)
    vertical = np.linalg.norm(np.diff(image, axis=0), axis=2)
    return np.concatenate((horizontal[region[:, :-1] & region[:, 1:]],
                           vertical[region[:-1, :] & region[1:, :]]))


def measure(original, output, *, mask, settings):
    """Measure subject change and background detail on unclipped RGB outputs.

    Distances are in processed pixels; background exclusion must cover the
    widest soft halo. All methods must share measurement settings.
    Empty regions and undefined ratios return None. Low subject error alone
    does not establish visual quality: compositing preserves it by construction.
    """
    original = rgb_image(original)
    output = rgb_image(output, bounded=False)
    if output.shape != original.shape:
        raise ValueError("Original and output image sizes must match.")
    subject = binary_mask(mask, shape=original.shape[:2])
    allowed = {"boundary_band_px", "background_exclusion_px", "border_band_px", "edge_threshold"}
    if set(settings) - allowed:
        raise ValueError(f"Unknown metric settings: {sorted(set(settings) - allowed)}")
    band = positive(settings.get("boundary_band_px", 8), "boundary_band_px")
    exclusion = positive(settings.get("background_exclusion_px", 32),
                         "background_exclusion_px", allow_zero=True)
    border_width = settings.get("border_band_px", 8)
    if isinstance(border_width, bool) or int(border_width) != border_width or border_width < 1:
        raise ValueError("border_band_px must be a positive integer.")
    threshold = positive(settings.get("edge_threshold", 1 / 255), "edge_threshold", allow_zero=True)
    if subject.any() and not subject.all():
        inside_distance, outside_distance = _distance(subject), _distance(~subject)
        boundary = ((subject & (inside_distance <= band))
                    | (~subject & (outside_distance <= band)))
        interior = subject & (inside_distance > band)
        background = ~subject & (outside_distance > exclusion)
    else:
        boundary = np.zeros_like(subject)
        interior, background = subject.copy(), ~subject
    border = np.ones_like(subject)
    width = int(border_width)
    border[width:-width, width:-width] = False
    before = _edge_magnitudes(original, background)
    after = _edge_magnitudes(output, background)
    before_mean = float(before.mean()) if before.size else None
    after_mean = float(after.mean()) if after.size else None
    ratio = after_mean / before_mean if before_mean is not None and before_mean > 0 else None
    return {
        "subject": _region_errors(original, output, subject),
        "subject_interior": _region_errors(original, output, interior),
        "boundary": _region_errors(original, output, boundary),
        "background": _region_errors(original, output, background),
        "image_border": _region_errors(original, output, border),
        "background_detail": {
            "edges": int(before.size), "gradient_mean_before": before_mean,
            "gradient_mean_after": after_mean, "gradient_ratio": ratio,
            "gradient_reduction": 1 - ratio if ratio is not None else None,
            "edge_fraction_before": float(np.mean(before > threshold)) if before.size else None,
            "edge_fraction_after": float(np.mean(after > threshold)) if after.size else None,
        },
        "numerical": {"output_min": float(output.min()), "output_max": float(output.max()),
                      "outside_unit_fraction": float(np.mean((output < 0) | (output > 1)))},
    }
