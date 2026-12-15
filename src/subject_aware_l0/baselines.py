"""Standard filters and a shared foreground/background compositing policy."""

import cv2
import numpy as np

from ._validation import positive, rgb_image, unit_map


def bilateral(image, *, diameter, sigma_color, sigma_space):
    """Filter float32 RGB with sigma_color in [0,1] intensity units.

    diameter is a positive odd window size; sigma_space is in processed pixels.
    OpenCV BORDER_REFLECT_101 is explicit (unlike L0's periodic boundary).
    """
    source = rgb_image(image)
    if isinstance(diameter, bool) or int(diameter) != diameter or diameter < 1 or diameter % 2 != 1:
        raise ValueError("diameter must be a positive odd integer.")
    color = positive(sigma_color, "sigma_color")
    space = positive(sigma_space, "sigma_space")
    return cv2.bilateralFilter(source.astype(np.float32), int(diameter), color,
                               space, borderType=cv2.BORDER_REFLECT_101).astype(np.float64)


def tvl1_per_channel(image, *, fidelity, iterations):
    """Quantize to uint8 and apply OpenCV TV-L1 separately to RGB channels.

    fidelity multiplies the L1 data term; larger values favor the observation.
    It is not a smoothing lambda comparable to L0. The returned float64 image
    retains OpenCV's 8-bit quantization, which must be reported in comparisons.
    """
    source = rgb_image(image)
    fidelity = positive(fidelity, "fidelity")
    if isinstance(iterations, bool) or int(iterations) != iterations or iterations < 1:
        raise ValueError("iterations must be a positive integer.")
    source_u8 = np.rint(source * 255).astype(np.uint8)
    output = np.empty_like(source_u8)
    for channel in range(3):
        observation = np.ascontiguousarray(source_u8[..., channel])
        destination = np.empty_like(observation)
        cv2.denoise_TVL1([observation], destination, fidelity, int(iterations))
        output[..., channel] = destination
    return output.astype(np.float64) / 255


def composite(original, smoothed, protection):
    """Use the same protection map across all compositing baselines."""
    original = rgb_image(original)
    smoothed = rgb_image(smoothed, bounded=False)
    if original.shape != smoothed.shape:
        raise ValueError("Original and smoothed image sizes must match.")
    alpha = unit_map(protection, shape=original.shape[:2])[..., None]
    return alpha * original + (1 - alpha) * smoothed
