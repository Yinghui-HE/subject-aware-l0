"""Compare a fixed sketch renderer after all six calibrated smoothing methods."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from subject_aware_l0.sketch import edge_map, pencil_sketch

METHODS = ['original', 'global_l0', 'weighted_l0_hard', 'weighted_l0_soft',
           'composite_l0', 'bilateral', 'tvl1_per_channel']
LABELS = ['Raw sketch', 'Global L0', 'Hard L0', 'Soft L0', 'Composite', 'Bilateral', 'TV-L1']
THRESHOLDS = [(30, 60), (60, 120), (90, 180)]


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def panel(paths, labels, title):
    out = Image.new('RGB', (len(paths) * 240, 370), 'white')
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=16)
    draw.text((8, 5), title, font=font, fill='black')
    for j, (path, label) in enumerate(zip(paths, labels)):
        draw.text((j * 240 + 8, 30), label, font=font, fill='black')
        im = ImageOps.contain(Image.open(path).convert('RGB'), (234, 310), Image.Resampling.LANCZOS)
        out.paste(im, (j * 240 + (240 - im.width) // 2, 55 + (310 - im.height) // 2))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'experiments/results_20')
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments/sketch_results')
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    gallery = output / 'gallery'
    gallery.mkdir(exist_ok=True)
    manifest = list(csv.DictReader((ROOT / 'experiments/manifest_20.csv').open()))
    records, coverage, hashes, blocks = [], {0.5: [], 0.7: []}, {}, []
    for row in manifest:
        name = row['image_id']
        source = args.results / name
        selected = json.loads((source / 'results.json').read_text())['selected']
        original = np.asarray(Image.open(ROOT / row['image_path']).convert('RGB')) / 255.
        mask = np.asarray(Image.open(ROOT / row['mask_path'])) > 0
        distance = cv2.distanceTransform((~mask).astype('uint8'), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        interior = np.ones(mask.shape, bool)
        interior[:8] = interior[-8:] = False
        interior[:, :8] = interior[:, -8:] = False
        regions = {'person': mask & interior, 'near_background': (~mask) & (distance <= 16) & interior,
                   'distant_background': (distance > 32) & interior}
        if any(not r.any() for r in regions.values()):
            raise ValueError(f'Empty measurement region: {name}')
        dest = output / 'renders' / name
        dest.mkdir(parents=True, exist_ok=True)
        hashes[name] = hashlib.sha256((source / 'selected_outputs.npz').read_bytes()).hexdigest()
        with np.load(source / 'selected_outputs.npz') as arrays:
            for target in [0.5, 0.7]:
                matched = [r for r in selected if r['target'] == target]
                if len(matched) != 6 or not all(r['matched'] for r in matched):
                    continue
                coverage[target].append(name)
                for method in METHODS:
                    rgb = original if method == 'original' else arrays[f'target_{target:.2f}_{method}']
                    for low, high in THRESHOLDS:
                        _, edges = edge_map(rgb, low, high)
                        rec = dict(image_id=name, scene_id=row['scene_id'], target=target,
                                   method=method, canny_low=low, canny_high=high)
                        rec.update({f'{key}_edge_fraction': float(edges[region].mean())
                                    for key, region in regions.items()})
                        records.append(rec)
                    edges, sketch = pencil_sketch(rgb)
                    Image.fromarray(sketch).save(dest / f'{target:.2f}_{method}.png')
                    Image.fromarray(255 - edges.astype('uint8') * 255).save(dest / f'{target:.2f}_{method}_edges.png')
                paths = [ROOT / row['image_path']] + [dest / f'{target:.2f}_{m}.png' for m in METHODS]
                filename = f'{name}_{target:.2f}.jpg'
                panel(paths, ['Photo'] + LABELS, f'{name} | background target {target:.0%} | shared Canny 60/120').save(gallery / filename, quality=94)
                blocks.append(f'<h2>{html.escape(name)}: {target:.0%} target</h2><img src="{filename}">')
        print(name, flush=True)
    write_csv(output / 'edge_density.csv', records)
    summaries = []
    for target in [0.5, 0.7]:
        for low, high in THRESHOLDS:
            for method in METHODS:
                subset = [r for r in records if r['target'] == target and r['canny_low'] == low and r['method'] == method]
                scenes = sorted({r['scene_id'] for r in subset})
                rec = dict(target=target, canny_low=low, canny_high=high, method=method,
                           images=len(subset), scenes=len(scenes))
                for key in regions:
                    metric = f'{key}_edge_fraction'
                    rec[metric] = float(np.mean([np.mean([r[metric] for r in subset if r['scene_id'] == s]) for s in scenes]))
                summaries.append(rec)
    write_csv(output / 'summary.csv', summaries)
    protocol = dict(source='Xu et al. (2011), Section 4.2 / Figure 13',
                    reproduction='Conceptual application reproduction; renderer settings are project choices, not exact author settings.',
                    thresholds=THRESHOLDS, main_threshold=[60, 120], grayscale='OpenCV RGB2GRAY, clipped float32; Canny input rounded uint8',
                    canny_aperture=3, canny_L2gradient=True, stroke_length_px=5, stroke_probability=0.55,
                    position_jitter_px=0.5, angle_jitter_radians=0.12, sobel_scale=0.125,
                    gradient_darkness_scale=0.25, seed=2831, foreground_ratio=0.2, exterior_halo_px=16,
                    excluded_border_px=8, scene_weighting='equal means of per-scene image means',
                    support=coverage, source_sha256=hashes,
                    numpy_version=np.__version__, opencv_version=cv2.__version__,
                    limitation='Edge density measures sparsity, not edge correctness, action recognition, or aesthetic quality.')
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    (gallery / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Sketch comparisons</title>'
        '<style>body{font-family:sans-serif;margin:24px}img{max-width:100%}</style><h1>Sports sketch comparisons</h1>'
        '<p>Photo, raw sketch and all six methods. Identical detector and seeded renderer. '
        '50% target: 20 images; 70% target: common matched subset. Density is not a quality score.</p>' + ''.join(blocks))
    print(f'{len(records)} detector measurements; {sum(map(len, coverage.values())) * 7} rendered sketches')


if __name__ == '__main__':
    main()
