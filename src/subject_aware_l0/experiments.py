"""Shared single-image comparison; settings are developmental, not strength-matched."""

from time import perf_counter

import numpy as np

from ._validation import binary_mask, positive, rgb_image
from .baselines import bilateral, composite, tvl1_per_channel
from .l0 import smooth
from .metrics import measure
from .weights import penalty_map, protection_map


DEFAULT_SETTINGS = {
    "lambda_background": 0.02,
    "lambda_foreground": 0.001,
    "soft_radius_px": 16,
    "kappa": 2.0,
    "beta_max": 100000.0,
    "bilateral": {"diameter": 19, "sigma_color": 0.15, "sigma_space": 6},
    "tvl1": {"fidelity": 1.0, "iterations": 100},
    "metrics": {"boundary_band_px": 8, "background_exclusion_px": 32,
                "border_band_px": 8, "edge_threshold": 1 / 255},
}


def compare(image, mask, *, settings, extra_controls=False):
    """Run six core methods, optionally adding two composited standard filters.

    All methods share the mask and measurement regions. L0 methods share a
    beta schedule anchored to lambda_background. Comparison parameters must
    be tuned on development scenes before any final evaluation is claimed.
    Results and measurements retain unclipped floating-point outputs.
    """
    image = rgb_image(image)
    subject = binary_mask(mask, shape=image.shape[:2])
    if not subject.any() or subject.all():
        raise ValueError("A photograph comparison needs both subject and background pixels.")
    background = positive(settings["lambda_background"], "lambda_background")
    foreground = positive(settings["lambda_foreground"], "lambda_foreground", allow_zero=True)
    if foreground > background:
        raise ValueError("Foreground penalty cannot exceed background penalty for subject protection.")
    radius = positive(settings["soft_radius_px"], "soft_radius_px")
    if settings["metrics"].get("background_exclusion_px", 32) < radius:
        raise ValueError("Background exclusion must cover the soft halo.")
    # Hard protection changes at the mask edge; soft protection fades outside it.
    protection = {mode: protection_map(subject, mode=mode, radius_px=radius)
                  for mode in ("hard", "soft")}
    weights = {mode: penalty_map(values, lambda_foreground=foreground,
                                 lambda_background=background)
               for mode, values in protection.items()}
    # Keep the optimization schedule identical across L0 variants.
    common = {"beta_init": 2 * background, "kappa": settings["kappa"],
              "beta_max": settings["beta_max"], "return_info": True}
    outputs, records = {}, {}

    def run(name, operation, *, background_method=None):
        started = perf_counter()
        result = operation()
        elapsed = perf_counter() - started
        output, solver = result if isinstance(result, tuple) else (result, None)
        if output.shape != image.shape or not np.isfinite(output).all():
            raise RuntimeError(f"Invalid numerical output: {name}")
        # Measure every output using the same subject and background regions.
        outputs[name] = output
        records[name] = {"operation_seconds": elapsed, "solver": solver,
                         "metrics": measure(image, output, mask=subject,
                                            settings=settings["metrics"])}
        if background_method:
            records[name]["cached_background_method"] = background_method
            records[name]["total_filter_and_composite_seconds"] = (
                records[background_method]["operation_seconds"] + elapsed)

    run("global_l0", lambda: smooth(image, background, **common))
    run("weighted_l0_hard", lambda: smooth(image, weights["hard"], **common))
    run("weighted_l0_soft", lambda: smooth(image, weights["soft"], **common))
    # Reuse global L0, then blend the original subject back into the image.
    run("composite_l0", lambda: composite(image, outputs["global_l0"], protection["soft"]),
        background_method="global_l0")
    run("bilateral", lambda: bilateral(image, **settings["bilateral"]))
    run("tvl1_per_channel", lambda: tvl1_per_channel(image, **settings["tvl1"]))
    # Optional controls separate mask access from the choice of background filter.
    if extra_controls:
        run("composite_bilateral", lambda: composite(image, outputs["bilateral"], protection["soft"]),
            background_method="bilateral")
        run("composite_tvl1", lambda: composite(image, outputs["tvl1_per_channel"], protection["soft"]),
            background_method="tvl1_per_channel")
    return outputs, records, protection, weights
