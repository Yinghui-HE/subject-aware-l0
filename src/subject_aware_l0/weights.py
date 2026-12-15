"""Fixed mask -> protection map -> spatial gradient-count penalty."""

import cv2
import numpy as np

from ._validation import binary_mask, positive, unit_map


def protection_map(mask, *, mode, radius_px=16):
    """Return H×W protection in [0, 1]; 1 protects the subject.

    Hard protection is binary. Soft protection stays 1 inside the mask and
    falls linearly to 0 over an exterior Euclidean distance of radius_px.
    Distances are measured between pixel centers at the processing resolution.
    """
    subject = binary_mask(mask)
    if mode not in {"hard", "soft"}:
        raise ValueError("mode must be 'hard' or 'soft'.")
    if mode == "hard":
        return subject.astype(np.float64)
    radius = positive(radius_px, "radius_px")
    if not subject.any() or subject.all():
        return subject.astype(np.float64)
    distance = cv2.distanceTransform((~subject).astype(np.uint8),
                                     cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.clip(1 - distance.astype(np.float64) / radius, 0, 1)


def penalty_map(protection, *, lambda_foreground, lambda_background):
    """Return lambda_bg * (1 - protection) + lambda_fg * protection."""
    protection = unit_map(protection)
    foreground = positive(lambda_foreground, "lambda_foreground", allow_zero=True)
    background = positive(lambda_background, "lambda_background", allow_zero=True)
    return background * (1 - protection) + foreground * protection
