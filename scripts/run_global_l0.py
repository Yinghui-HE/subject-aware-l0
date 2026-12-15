"""Run original global L0 on one photograph and save reproducible diagnostics.

This exploratory demo does not select final parameters or evaluate subject
protection. Inputs are display RGB / 255; numerical outputs are not clipped.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from subject_aware_l0.l0 import smooth


def save_rgb(path, values):
    pixels = np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)
    if not cv2.imwrite(str(path), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Failed to save {path}')


def gradient_mean(image):
    # Exclude artificial wrap-around edges from this descriptive statistic.
    horizontal = np.linalg.norm(np.diff(image, axis=1), axis=2)
    vertical = np.linalg.norm(np.diff(image, axis=0), axis=2)
    return float((horizontal.sum() + vertical.sum()) /
                 (horizontal.size + vertical.size))


def save_border_diagnostic(path, source, periodic, padded, band):
    """Enlarge top/bottom border strips; difference is amplified for visibility."""
    panels = []
    for label, image in [('Original', source), ('Periodic', periodic),
                         ('Reflect pad + crop', padded),
                         ('Abs difference x10', np.abs(periodic - padded) * 10)]:
        strip = np.concatenate([image[:band], image[-band:]], axis=0)
        strip = np.rint(np.clip(strip, 0, 1) * 255).astype(np.uint8)
        strip = cv2.resize(strip, (384, 144), interpolation=cv2.INTER_NEAREST)
        panel = np.full((180, 384, 3), 247, dtype=np.uint8)
        panel[36:] = strip
        cv2.putText(panel, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (30, 30, 30), 1, cv2.LINE_AA)
        panels.append(panel)
    save_rgb(path, np.concatenate(panels, axis=1).astype(float) / 255)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/global_l0_demo')
    parser.add_argument('--max-side', type=int, default=512)
    parser.add_argument('--lambdas', type=float, nargs='+', default=[0.005, 0.02, 0.08])
    parser.add_argument('--padding', type=int, default=32)
    args = parser.parse_args()
    if args.max_side < 2 or args.padding < 0:
        parser.error('max-side must be >= 2 and padding must be nonnegative.')
    if any(not np.isfinite(v) or v <= 0 or 2*v >= 1e5 for v in args.lambdas):
        parser.error('Every lambda must be finite, positive, and below 50000.')
    pixels = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if pixels is None:
        parser.error(f'Cannot read {args.input}')
    if min(pixels.shape[:2]) < 2:
        parser.error('The photograph demo requires height and width >= 2.')
    original_shape = list(pixels.shape)
    ratio = min(1., args.max_side / max(pixels.shape[:2]))
    if ratio < 1:
        pixels = cv2.resize(pixels, (max(2, round(pixels.shape[1] * ratio)),
                                     max(2, round(pixels.shape[0] * ratio))),
                            interpolation=cv2.INTER_AREA)
    source = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB).astype(np.float64) / 255
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / 'input.npy', source)
    save_rgb(args.output / 'input.png', source)
    results = {'Original': source}
    metadata = {'kind': 'exploratory_original_global_l0',
                'input_name': args.input.name,
                'input_file_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
                'processed_array_sha256': hashlib.sha256(source.tobytes()).hexdigest(),
                'original_shape': original_shape, 'processing_shape': list(source.shape),
                'resize': 'OpenCV INTER_AREA, maximum side ' + str(args.max_side),
                'color': 'display RGB / 255; no linearization',
                'environment': {'python': platform.python_version(),
                                'numpy': np.__version__, 'opencv': cv2.__version__},
                'methods': {}}
    border = np.zeros(source.shape[:2], dtype=bool)
    band = min(8, min(source.shape[:2]) // 2)
    border[:band] = border[-band:] = True
    border[:, :band] = border[:, -band:] = True
    for index, strength in enumerate(args.lambdas):
        start = time.perf_counter()
        output, info = smooth(source, strength, return_info=True)
        elapsed = time.perf_counter() - start
        stem = f'l0_{index}_lambda_{strength:g}'
        np.save(args.output / (stem + '.npy'), output)
        save_rgb(args.output / (stem + '.png'), output)
        np.testing.assert_allclose(output.mean((0, 1)), source.mean((0, 1)), atol=1e-11)
        if not np.isfinite(output).all():
            raise RuntimeError('Nonfinite solver output')
        record = {'lambda': strength, 'seconds': elapsed, 'solver': info,
                  'mean_gradient_without_wrap': gradient_mean(output),
                  'input_mean_gradient_without_wrap': gradient_mean(source),
                  'channel_mean_error_max': float(np.max(np.abs(output.mean((0, 1)) - source.mean((0, 1)))))}
        if args.padding:
            # Boundary sensitivity only, not an alternative original algorithm.
            p = args.padding
            padded = np.pad(source, ((p, p), (p, p), (0, 0)), mode='reflect')
            padded_result = smooth(padded, strength)[p:-p, p:-p]
            np.save(args.output / (stem + '_reflect_padded.npy'), padded_result)
            save_rgb(args.output / (stem + '_reflect_padded.png'), padded_result)
            delta = np.mean(np.abs(output - padded_result), axis=2)
            record['boundary_sensitivity'] = {
                'padding_pixels': p, 'diagnostic_border_band_pixels': band,
                'border_mae': float(delta[border].mean()),
                'interior_mae': float(delta[~border].mean()) if (~border).any() else None,
                'note': 'Periodic original vs reflect-padded periodic solve; neither is ground truth.'}
            save_border_diagnostic(args.output / (stem + '_border_diagnostic.png'),
                                   source, output, padded_result, band)
        metadata['methods'][stem] = record
        results[f'lambda = {strength:g}'] = output
        print(stem, f'{elapsed:.2f}s', flush=True)
    # Keep aspect ratio; labels are outside image pixels.
    h, w = source.shape[:2]
    panel_w = max(256, min(512, w))
    panel_h = round(h * panel_w / w)
    panels = []
    for label, output in results.items():
        rgb = np.rint(np.clip(output, 0, 1) * 255).astype(np.uint8)
        panel = np.full((panel_h + 36, panel_w, 3), 247, dtype=np.uint8)
        panel[36:] = cv2.resize(rgb, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
        cv2.putText(panel, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (30, 30, 30), 1, cv2.LINE_AA)
        panels.append(panel)
    save_rgb(args.output / 'comparison.png', np.concatenate(panels, axis=1).astype(float) / 255)
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    print(f'Saved numerical outputs, comparison, and diagnostics to {args.output}')


if __name__ == '__main__':
    main()
