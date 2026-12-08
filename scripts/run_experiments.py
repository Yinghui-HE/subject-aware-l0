"""Inspect the experiment plan. Actual execution is intentionally not enabled."""

import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_COLUMNS = {
    "image_id", "scene_id", "split", "image_path", "mask_path", "prompt_path", "notes"
}


def read_manifest(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError("Manifest is missing required columns.")
        rows = list(reader)
    ids = set()
    scene_splits = {}
    for row in rows:
        if not all(row.get(key) for key in REQUIRED_COLUMNS - {"notes"}):
            raise ValueError("Manifest has an empty required field.")
        if row["image_id"] in ids:
            raise ValueError(f"Duplicate image_id: {row['image_id']}")
        ids.add(row["image_id"])
        if row["split"] not in {"dev", "eval"}:
            raise ValueError("Split must be dev or eval.")
        previous = scene_splits.setdefault(row["scene_id"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"Scene crosses dev/eval splits: {row['scene_id']}")
        for key in ("image_path", "mask_path", "prompt_path"):
            relative = Path(row[key])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"{key} must be a path within the project.")
            if not (PROJECT_ROOT / relative).is_file():
                raise ValueError(f"Missing input: {row[key]}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "configs/development.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["split"] not in {"dev", "eval"}:
        raise ValueError("Config split must be dev or eval.")
    rows = read_manifest(PROJECT_ROOT / config["manifest"])
    selected = [row for row in rows if row["split"] == config["split"]]
    print(f"Status: {config['status']}")
    print(f"Manifest: {len(rows)} images total; {len(selected)} in {config['split']}")
    print(f"Scenes in selected split: {len({row['scene_id'] for row in selected})}")
    print("Planned methods: " + ", ".join(config["methods"]))
    if not args.dry_run:
        raise SystemExit("Execution is not implemented. Use --dry-run to inspect the plan.")
    if not selected:
        print("No images registered yet. Add reviewed inputs to data/manifest.csv.")
    print("Dry run only: no algorithms ran and no experiment outputs were written.")


if __name__ == "__main__":
    main()
