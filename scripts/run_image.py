"""Run a development comparison on a photograph and a fixed subject mask.

This pilot does not implement parameter sweeps or final evaluation selection.
The input mask must already align with the processed photograph; it is never
silently resized. SAM prompt metadata can be carried into the saved run.
"""

import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from subject_aware_l0._validation import binary_mask
from subject_aware_l0.experiments import DEFAULT_SETTINGS, compare


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_rgb(path, values):
    array = np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)
    if not cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not save {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--mask-metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--config", type=Path,
                        help="Complete settings object; omit for illustrative pilot settings.")
    parser.add_argument("--extra-controls", action="store_true")
    args = parser.parse_args()
    if args.max_side < 2:
        parser.error("max-side must be at least 2.")
    pixels = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    mask_pixels = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
    if pixels is None or mask_pixels is None:
        parser.error("Cannot read the photograph or mask.")
    original_shape = list(pixels.shape)
    # Resize a working copy; the source photograph is left unchanged.
    factor = min(1.0, args.max_side / max(pixels.shape[:2]))
    if factor < 1:
        pixels = cv2.resize(pixels, (max(1, round(pixels.shape[1] * factor)),
                                     max(1, round(pixels.shape[0] * factor))),
                            interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB).astype(np.float64) / 255
    # Masks must already match this processing resolution.
    mask = binary_mask(mask_pixels, shape=image.shape[:2])
    settings = (json.loads(args.config.read_text(encoding="utf-8"))
                if args.config else deepcopy(DEFAULT_SETTINGS))
    mask_metadata = (json.loads(args.mask_metadata.read_text(encoding="utf-8"))
                     if args.mask_metadata else None)
    # Fail before expensive computation rather than overwrite saved evidence.
    args.output.mkdir(parents=True, exist_ok=False)
    outputs, records, protection, weights = compare(
        image, mask, settings=settings, extra_controls=args.extra_controls)
    np.save(args.output / "input.npy", image)
    save_rgb(args.output / "original.png", image)
    if not cv2.imwrite(str(args.output / "mask.png"), mask.astype(np.uint8) * 255):
        raise OSError("Could not save fixed mask.")
    for mode in protection:
        np.save(args.output / f"protection_{mode}.npy", protection[mode])
        np.save(args.output / f"penalty_{mode}.npy", weights[mode])
        save_rgb(args.output / f"protection_{mode}.png",
                 np.repeat(protection[mode][..., None], 3, axis=2))
    overlay = image.copy()
    overlay[mask] = 0.55 * image[mask] + 0.45 * np.array([0.1, 0.9, 0.4])
    save_rgb(args.output / "mask_overlay.png", overlay)
    # Keep full-precision arrays as well as viewable PNGs.
    for name, output in outputs.items():
        np.save(args.output / f"{name}.npy", output)
        save_rgb(args.output / f"{name}.png", output)

    fields = ["method", "subject_mae", "subject_rmse", "background_gradient_ratio",
              "background_gradient_reduction", "boundary_mae", "operation_seconds"]
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, record in records.items():
            m = record["metrics"]
            writer.writerow({"method": name, "subject_mae": m["subject"]["mae"],
                             "subject_rmse": m["subject"]["rmse"],
                             "background_gradient_ratio": m["background_detail"]["gradient_ratio"],
                             "background_gradient_reduction": m["background_detail"]["gradient_reduction"],
                             "boundary_mae": m["boundary"]["mae"],
                             "operation_seconds": record["operation_seconds"]})

    panels = {"original": image, "fixed_mask_overlay": overlay,
              "soft_protection": np.repeat(protection["soft"][..., None], 3, axis=2), **outputs}
    width = min(320, image.shape[1])
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    tiles = []
    for name, values in panels.items():
        display = np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)
        tile = np.full((height + 28, width, 3), 245, dtype=np.uint8)
        tile[28:] = cv2.resize(display, (width, height), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, name, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (20, 20, 20), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % 3:
        tiles.append(np.full_like(tiles[0], 245))
    grid = np.concatenate([np.concatenate(tiles[i:i+3], axis=1)
                           for i in range(0, len(tiles), 3)], axis=0)
    save_rgb(args.output / "comparison.png", grid.astype(np.float64) / 255)
    metadata = {"kind": "development_pipeline_pilot_not_final_evaluation",
                "strength_matched": False, "settings": settings,
                "inputs": {"image_name": args.image.name, "image_sha256": digest(args.image),
                           "mask_name": args.mask.name, "mask_sha256": digest(args.mask),
                           "original_shape": original_shape, "processed_shape": list(image.shape),
                           "processing": "RGB/255; optional OpenCV INTER_AREA resize"},
                "mask_provenance": mask_metadata, "mask_review_status": "not_recorded_by_this_runner",
                "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                "opencv": cv2.__version__, "platform": platform.platform()},
                "methods": records}
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"Completed {len(outputs)} methods; saved images, float arrays, maps, CSV and metadata to {args.output}")
    print("Development pipeline pilot only: parameters are not strength-matched or frozen.")


if __name__ == "__main__":
    main()
