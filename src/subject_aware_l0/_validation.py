"""Input conventions shared by the numerical methods."""

import numpy as np


def rgb_image(image, *, bounded=True):
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or min(array.shape[:2]) < 1:
        raise ValueError("Expected a nonempty H x W x 3 RGB image.")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError("Images must be floating point; convert uint8 RGB with / 255.")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("Image must contain only finite values.")
    if bounded and (np.any(array < 0) or np.any(array > 1)):
        raise ValueError("Input image must lie in [0, 1].")
    return array


def binary_mask(mask, *, shape=None):
    array = np.asarray(mask)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("Mask must be a nonempty H x W array.")
    if shape is not None and array.shape != shape:
        raise ValueError("Mask and image sizes must match.")
    if not np.isfinite(array).all():
        raise ValueError("Mask must contain only finite values.")
    if not (np.isin(array, [0, 1]).all() or np.isin(array, [0, 255]).all()):
        raise ValueError("Use a binary mask (bool, 0/1, or 0/255), not probabilities.")
    return array != 0


def unit_map(values, *, shape=None):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("Protection must be a nonempty H x W array.")
    if shape is not None and array.shape != shape:
        raise ValueError("Protection and image sizes must match.")
    if not np.isfinite(array).all() or np.any(array < 0) or np.any(array > 1):
        raise ValueError("Protection values must be finite and in [0, 1].")
    return array


def positive(value, name, *, allow_zero=False):
    number = float(value)
    if not np.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}.")
    return number
