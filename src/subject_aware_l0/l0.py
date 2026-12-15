"""Half-quadratic L0 smoothing with periodic forward differences.

See Xu et al. (2011), equations 6--12 and Algorithm 1. This solver approximates
the nonconvex objective; it does not guarantee a global minimum.
"""

import numpy as np

from ._validation import positive, rgb_image


def _gradient(image):
    return (np.roll(image, -1, axis=1) - image,
            np.roll(image, -1, axis=0) - image)


def _adjoint(horizontal, vertical):
    return (np.roll(horizontal, 1, axis=1) - horizontal
            + np.roll(vertical, 1, axis=0) - vertical)


def _laplacian_spectrum(height, width):
    # Eigenvalues of D_x^T D_x + D_y^T D_y, including singleton axes.
    return (4 * np.sin(np.pi * np.fft.fftfreq(height))[:, None] ** 2
            + 4 * np.sin(np.pi * np.fft.fftfreq(width))[None, :] ** 2)


def smooth(image, penalty=0.02, *, kappa=2.0, beta_max=1e5, beta_init=None,
           return_info=False):
    """Smooth RGB [0,1] with a scalar or H×W gradient-count penalty.

    Use periodic differences and a joint RGB threshold. beta starts at
    2*max(penalty), then grows by kappa until beta_max. Set beta_init to
    share a schedule across methods. Return unclipped float64 output.
    A zero penalty map returns the input; a zero foreground penalty in a
    mixed map does not force foreground pixels to remain unchanged.
    """
    source = rgb_image(image)
    height, width = source.shape[:2]
    weights = np.asarray(penalty, dtype=np.float64)
    if weights.ndim not in (0, 2) or (weights.ndim == 2 and weights.shape != (height, width)):
        raise ValueError("Penalty must be a scalar or an H x W array matching the image.")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Penalty must be finite and nonnegative.")
    kappa = positive(kappa, "kappa")
    if kappa <= 1:
        raise ValueError("kappa must be greater than 1.")
    beta_max = positive(beta_max, "beta_max")
    if beta_init is not None:
        beta_init = positive(beta_init, "beta_init")
        if beta_init >= beta_max:
            raise ValueError("beta_init must be smaller than beta_max.")
    maximum = float(np.max(weights))
    result = source.copy()
    betas = []
    beta = None
    if maximum > 0:
        beta = beta_init if beta_init is not None else 2 * maximum
        if not np.isfinite(beta) or beta <= 0 or beta >= beta_max:
            raise ValueError("Initial beta must be finite, positive, and below beta_max.")
        if (np.log(beta_max) - np.log(beta)) / np.log(kappa) > 10000:
            raise ValueError("Schedule exceeds 10000 iterations; increase kappa.")
        spectrum = _laplacian_spectrum(height, width)[..., None]
        source_fft = np.fft.fft2(source, axes=(0, 1))
        while beta < beta_max:
            horizontal, vertical = _gradient(result)
            energy = np.sum(horizontal ** 2 + vertical ** 2, axis=2)
            # Strict inequality matches the distributed MATLAB convention;
            # either choice is a minimizer at exact equality.
            remove = energy < weights / beta
            horizontal[remove] = 0
            vertical[remove] = 0
            rhs = source_fft + beta * np.fft.fft2(
                _adjoint(horizontal, vertical), axes=(0, 1))
            result = np.fft.ifft2(rhs / (1 + beta * spectrum), axes=(0, 1)).real
            betas.append(float(beta))
            beta *= kappa
    if not return_info:
        return result
    return result, {
        "boundary": "periodic", "joint_rgb_threshold": True,
        "beta_initial": betas[0] if betas else None,
        "beta_max": beta_max, "kappa": kappa, "iterations": len(betas),
        "beta_values": betas, "beta_after_last": beta,
        "penalty_min": float(np.min(weights)), "penalty_max": maximum,
        "output_min": float(result.min()), "output_max": float(result.max()),
        "outside_unit_fraction": float(np.mean((result < 0) | (result > 1))),
    }
