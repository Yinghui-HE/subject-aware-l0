"""Compare our 2D L0 output with the authors' published basketball PNGs."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from subject_aware_l0.l0 import smooth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/paper_reference_check')
    args = parser.parse_args()
    data = ROOT / 'data/paper_examples'
    sources = json.loads((data / 'basketball_sources.json').read_text())
    for entry in sources['files']:
        if hashlib.sha256((data / entry['path']).read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Published input/reference file changed: ' + entry['path'])
    source = cv2.imread(str(data / 'basketball/basketball.png'))
    rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB).astype(np.float64) / 255
    args.output.mkdir(parents=True, exist_ok=False)
    rows, panels = [], []
    for strength in (0.005, 0.015, 0.02):
        output, solver = smooth(rgb, strength, return_info=True)
        pixels = np.rint(np.clip(output, 0, 1) * 255).astype(np.uint8)
        pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        reference = cv2.imread(str(data / f'basketball/{strength:g}_s.png'))
        if reference.shape != pixels.shape:
            raise ValueError('Reference and output shapes differ.')
        # Compare decoded 8-bit pixels, not PNG bytes or unavailable MATLAB floats.
        delta = pixels.astype(np.int16) - reference.astype(np.int16)
        record = {'lambda': strength, 'mae_8bit': float(np.abs(delta).mean()),
                  'max_abs_8bit': int(np.abs(delta).max()),
                  'equal_channel_fraction': float(np.mean(delta == 0)), 'solver': solver}
        rows.append(record)
        np.save(args.output / f'ours_{strength:g}.npy', output)
        if not cv2.imwrite(str(args.output / f'ours_{strength:g}.png'), pixels):
            raise OSError('Cannot save result.')
        strip = []
        for title, image in [('Input', source), ('Author', reference), ('Ours', pixels)]:
            panel = np.full((source.shape[0] + 40, source.shape[1], 3), 255, np.uint8)
            panel[40:] = image
            cv2.putText(panel, title, (6, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (25, 25, 25), 1, cv2.LINE_AA)
            strip.append(panel)
        panels.append(np.concatenate(strip, axis=1))
        if strength == 0.015:
            cv2.imwrite(str(args.output / 'figure7_comparison.png'), panels[-1])
        print(f'lambda={strength:g}: MAE={record["mae_8bit"]}, max={record["max_abs_8bit"]}', flush=True)
    cv2.imwrite(str(args.output / 'comparison.png'), np.concatenate(panels, axis=0))
    metadata = {'kind': 'published_2d_output_comparison', 'shape': list(rgb.shape),
                'resize': 'none', 'color': 'display RGB / 255', 'sources': sources,
                'paper_relation': 'Figure 7 uses this basketball image at lambda=0.015.',
                'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                                'opencv': cv2.__version__}, 'results': rows,
                'limits': 'Reference PNG equality does not establish equality of unquantized arrays; MATLAB was not executed.'}
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    if any(row['max_abs_8bit'] for row in rows):
        raise SystemExit('Reference mismatch: inspect saved results before making reproduction claims.')


if __name__ == '__main__':
    main()
