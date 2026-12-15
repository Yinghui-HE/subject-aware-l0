"""Run all eight methods on synthetic data; this is not a photograph experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from subject_aware_l0.baselines import bilateral, composite, tvl1_per_channel
from subject_aware_l0.l0 import smooth
from subject_aware_l0.metrics import measure
from subject_aware_l0.weights import penalty_map, protection_map


def synthetic_input():
    y, x = np.mgrid[:128, :192]
    texture = 0.035 * np.sin(x * 1.7) * np.cos(y * 1.3)
    source = np.empty((128, 192, 3), dtype=np.float64)
    source[:] = [0.40, 0.50, 0.58]
    source += texture[..., None]
    source[:, 125:] += [0.12, 0.08, -0.06]
    mask = ((x - 80) ** 2 / 18 ** 2 + (y - 64) ** 2 / 37 ** 2 < 1)
    mask |= (np.abs(y - (0.5 * x + 9)) < 2) & (x >= 81) & (x <= 129)
    foreground = np.empty_like(source)
    foreground[:] = [0.72, 0.31, 0.19]
    foreground += (0.025 * np.sin(x * 1.4))[..., None]
    source[mask] = foreground[mask]
    return source, mask


def save_rgb(path, image):
    quantized = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    if not cv2.imwrite(str(path), cv2.cvtColor(quantized, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not save {path}")
    return quantized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/synthetic_smoke")
    args = parser.parse_args()
    # Fail rather than overwrite an existing saved result.
    args.output.mkdir(parents=True, exist_ok=False)
    source, mask = synthetic_input()
    settings = {"lambda_background": 0.02, "lambda_foreground": 0.001,
                "radius_px": 8, "beta_init": 0.04, "beta_max": 1e5, "kappa": 2,
                "bilateral": {"diameter": 19, "sigma_color": 0.15, "sigma_space": 6},
                "tvl1": {"fidelity": 1, "iterations": 100},
                "metrics": {"boundary_band_px": 3, "background_exclusion_px": 8,
                            "border_band_px": 4, "edge_threshold": 1 / 255}}
    hard = protection_map(mask, mode="hard")
    soft = protection_map(mask, mode="soft", radius_px=settings["radius_px"])
    maps = {"hard": hard, "soft": soft}
    np.save(args.output / "input.npy", source)
    save_rgb(args.output / "original.png", source)
    if not cv2.imwrite(str(args.output / "mask.png"), mask.astype(np.uint8) * 255):
        raise OSError("Could not save mask")
    for name, protection in maps.items():
        np.save(args.output / f"protection_{name}.npy", protection)
        save_rgb(args.output / f"protection_{name}.png", np.repeat(protection[..., None], 3, axis=2))
        weights = penalty_map(protection, lambda_foreground=settings["lambda_foreground"],
                              lambda_background=settings["lambda_background"])
        np.save(args.output / f"penalty_{name}.npy", weights)
    common = {key: settings[key] for key in ("beta_init", "beta_max", "kappa")}
    results, records = {}, {}

    def run(name, operation):
        start = time.perf_counter()
        value = operation()
        elapsed = time.perf_counter() - start
        output, solver = value if isinstance(value, tuple) else (value, None)
        if output.shape != source.shape or not np.isfinite(output).all():
            raise RuntimeError(f"Invalid output from {name}")
        results[name] = output
        np.save(args.output / f"{name}.npy", output)
        save_rgb(args.output / f"{name}.png", output)
        records[name] = {"operation_seconds": elapsed, "solver": solver,
                         "metrics": measure(source, output, mask=mask, settings=settings["metrics"])}

    run("global_l0", lambda: smooth(source, settings["lambda_background"], return_info=True, **common))
    for name, protection in maps.items():
        weights = penalty_map(protection, lambda_foreground=settings["lambda_foreground"],
                              lambda_background=settings["lambda_background"])
        run(f"weighted_l0_{name}", lambda: smooth(source, weights, return_info=True, **common))
    run("composite_l0", lambda: composite(source, results["global_l0"], soft))
    run("bilateral", lambda: bilateral(source, **settings["bilateral"]))
    run("tvl1_per_channel", lambda: tvl1_per_channel(source, **settings["tvl1"]))
    run("composite_bilateral", lambda: composite(source, results["bilateral"], soft))
    run("composite_tvl1", lambda: composite(source, results["tvl1_per_channel"], soft))
    panels = []
    for name, output in {"original_synthetic": source, **results}.items():
        rgb = np.rint(np.clip(output, 0, 1) * 255).astype(np.uint8)
        rgb = cv2.resize(rgb, (384, 256), interpolation=cv2.INTER_NEAREST)
        panel = np.full((284, 384, 3), 245, dtype=np.uint8)
        panel[28:] = rgb
        cv2.putText(panel, name, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (20, 20, 20), 1, cv2.LINE_AA)
        panels.append(panel)
    grid = np.concatenate([np.concatenate(panels[i:i + 3], axis=1) for i in (0, 3, 6)], axis=0)
    save_rgb(args.output / "comparison.png", grid.astype(np.float64) / 255)
    metadata = {"kind": "synthetic_smoke_not_research_results", "settings": settings,
                "input_sha256": hashlib.sha256(source.tobytes()).hexdigest(),
                "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                "opencv": cv2.__version__, "platform": platform.platform()},
                "timing_note": "Composite timings exclude their cached background filter cost.",
                "methods": records}
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(f"Completed {len(results)} methods on synthetic input: {args.output}")


if __name__ == "__main__":
    main()
