"""Inspect a formal plan or run exploratory comparisons from a mask review CSV."""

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


def load_review(path, root):
    """Read candidate inputs; retain mask warnings for exploratory analysis."""
    with path.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    ids = set()
    required = {'image_id', 'scene_id', 'image_path', 'mask_path',
                'prompt_metadata_path', 'review_status', 'review_notes'}
    for row in rows:
        if not required.issubset(row) or not all(row[k] for k in required - {'review_notes'}):
            raise ValueError('Mask review CSV is missing required fields.')
        name = row['image_id']
        if name in ids or Path(name).name != name or name in {'.', '..'}:
            raise ValueError('Image IDs must be unique safe folder names.')
        ids.add(name)
        for key in ('image_path', 'mask_path', 'prompt_metadata_path'):
            relative = Path(row[key])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Input paths must stay within input-root.')
            path = root / relative
            if root.resolve() not in path.resolve().parents or not path.is_file():
                raise ValueError(f'Missing or external input: {row[key]}')
    if not rows:
        raise ValueError('No candidate images in mask review CSV.')
    return rows


def run_batch(args):
    import hashlib
    import html
    import subprocess
    import sys
    from time import perf_counter
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))
    from subject_aware_l0.experiments import DEFAULT_SETTINGS

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    review = args.review_csv or args.input_root / 'data/mask_review.csv'
    rows = load_review(review, args.input_root)
    # Verify the selected mask and processed image against their recorded run.
    for row in rows:
        meta = json.loads((args.input_root / row['prompt_metadata_path']).read_text())
        for key, hashkey in [('image_path', 'processed_image_sha256'), ('mask_path', 'mask_sha256')]:
            if digest(args.input_root / row[key]) != meta[hashkey]:
                raise ValueError(f'Input changed since mask preparation: {row["image_id"]}')
    print(f'Exploratory comparison: {len(rows)} photos, {len({r["scene_id"] for r in rows})} scene groups.', flush=True)
    if args.dry_run:
        print('Inputs verified. No filtering ran; mask review and strength matching are pending.')
        return
    if args.output is None:
        raise ValueError('--output is required for exploratory execution.')
    settings = json.loads(args.settings.read_text()) if args.settings else DEFAULT_SETTINGS
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'mask_review_snapshot.csv').write_bytes(review.read_bytes())
    config = args.output / 'settings.json'
    config.write_text(json.dumps(settings, indent=2) + '\n')
    batch = {'kind': 'exploratory_photo_comparison', 'strength_matched': False,
             'evaluation_split_frozen': False, 'status': 'running', 'completed_images': 0,
             'review_sha256': digest(review), 'settings_sha256': digest(config),
             'image_count': len(rows), 'scene_count': len({r['scene_id'] for r in rows}),
             'settings': settings, 'images': []}
    run_path = args.output / 'batch.json'
    run_path.write_text(json.dumps(batch, indent=2) + '\n')
    metrics_path = args.output / 'metrics.csv'
    with metrics_path.open('w', newline='', encoding='utf-8') as handle:
        writer = None
        for index, row in enumerate(rows):
            started = perf_counter()
            folder = args.output / row['image_id']
            command = [sys.executable, str(PROJECT_ROOT / 'scripts/run_image.py'),
                       '--image', str(args.input_root / row['image_path']),
                       '--mask', str(args.input_root / row['mask_path']),
                       '--mask-metadata', str(args.input_root / row['prompt_metadata_path']),
                       '--output', str(folder), '--config', str(config)]
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                batch['status'] = 'failed'
                batch['failed_image'] = row['image_id']
                run_path.write_text(json.dumps(batch, indent=2) + '\n')
                raise RuntimeError(result.stderr or result.stdout)
            # Carry review notes into every output; provisional masks remain explicit.
            metadata = json.loads((folder / 'run.json').read_text())
            metadata.update(image_id=row['image_id'], scene_id=row['scene_id'],
                            kind=batch['kind'], mask_review_status=row['review_status'],
                            mask_review_notes=row['review_notes'])
            (folder / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
            with (folder / 'metrics.csv').open(newline='') as csv_input:
                measurements = list(csv.DictReader(csv_input))
            for measurement in measurements:
                record = {'image_id': row['image_id'], 'scene_id': row['scene_id'],
                          'mask_review_status': row['review_status'], **measurement}
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
            handle.flush()
            batch['images'].append({'image_id': row['image_id'], 'scene_id': row['scene_id'],
                'mask_review_status': row['review_status'], 'mask_review_notes': row['review_notes'],
                'seconds': perf_counter()-started, 'methods': len(measurements)})
            batch['completed_images'] = index+1
            run_path.write_text(json.dumps(batch, indent=2) + '\n')
            print(f'{index+1}/{len(rows)} {row["image_id"]}: {len(measurements)} methods, {perf_counter()-started:.1f}s', flush=True)
    batch['status'] = 'completed'
    run_path.write_text(json.dumps(batch, indent=2) + '\n')
    cards = []
    for row in rows:
        name = html.escape(row['image_id'])
        cards.append(f'<section><h2>{name}</h2><p>{html.escape(row["review_status"])}: '
                     f'{html.escape(row["review_notes"])}</p><a href="{name}/comparison.png">'
                     f'<img src="{name}/comparison.png" alt="{name} six-method comparison"></a></section>')
    document = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Exploratory comparisons</title>'
                '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:16px}'
                'section{margin:36px 0;border-top:1px solid #ccc}img{max-width:100%;height:auto}'
                f'h2{{overflow-wrap:anywhere}}</style><h1>{len(rows)}-photo exploratory comparison</h1>'
                '<p>Parameters are not strength-matched. Masks need fine review. This is not final evaluation.</p>'
                + ''.join(cards) + '</html>')
    (args.output / 'index.html').write_text(document, encoding='utf-8')
    print(f'Completed {len(rows)} photos; combined metrics and gallery: {args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "configs/development.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument('--exploratory', action='store_true')
    parser.add_argument('--input-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--review-csv', type=Path)
    parser.add_argument('--settings', type=Path, help='Complete single-image settings JSON.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.exploratory:
        run_batch(args)
        return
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
        raise SystemExit("Use scripts/run_evaluation.py for calibrated evaluation; --dry-run inspects this plan and --exploratory runs candidate comparisons.")
    if not selected:
        print("No images registered yet. Add reviewed inputs to data/manifest.csv.")
    print("Dry run only: no algorithms ran and no experiment outputs were written.")


if __name__ == "__main__":
    main()
