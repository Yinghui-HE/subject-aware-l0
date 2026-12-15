"""Report examples and threshold sensitivity from the complete sketch experiment."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'experiments/sketch_results'
OUT = ROOT / 'report/figures'
METHODS = ['original', 'global_l0', 'weighted_l0_hard', 'weighted_l0_soft',
           'composite_l0', 'bilateral', 'tvl1_per_channel']
LABELS = ['Raw sketch', 'Global L0', 'Hard L0', 'Soft L0', 'Composite', 'Bilateral', 'TV-L1']

# Examples are selected for readable subjects and contrasting failure modes, not metric rank.
choices = [
    dict(image_id='outdoor_whiskey_rail_01', target=.7, label='Whiskey Rail (70%)', crop=None),
    dict(image_id='outdoor_throng_01', target=.7, label='Throng (70%)', crop=None),
    dict(image_id='ski_02', target=.5, label='Ski 02 (50%)', crop=None),
    dict(image_id='ski_01', target=.7, label='Ski 01 (70%)', crop=[222, 366, 329, 490]),
    dict(image_id='outdoor_mtb_whistler_02', target=.7, label='Whistler (70%)', crop=[170, 280, 302, 365]),
]
(DATA / 'figure_selection.json').write_text(json.dumps(dict(
    basis='Full-image examples selected for interpretability; Ski 01 and Whistler detail crops selected after reviewing all 20 cases and approved by the author; all eligible images remain in the aggregates and gallery.',
    examples=choices), indent=2) + '\n')
manifest = {r['image_id']: r for r in csv.DictReader((ROOT / 'experiments/manifest_20.csv').open())}
for rows, name, height in [(choices[:3], 'sketch_comparison', 6.1), (choices[3:], 'sketch_details', 3.9)]:
    columns = METHODS if name == 'sketch_comparison' else ['photo'] + METHODS[1:5]
    labels = LABELS if name == 'sketch_comparison' else ['Photo'] + LABELS[1:5]
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(11.6, height), squeeze=False)
    for i, row in enumerate(rows):
        for j, method in enumerate(columns):
            path = ROOT / manifest[row['image_id']]['image_path'] if method == 'photo' else DATA / 'renders' / row['image_id'] / f"{row['target']:.2f}_{method}.png"
            im = Image.open(path)
            if row['crop']:
                im = im.crop(row['crop'])
            ax = axes[i, j]
            ax.imshow(im, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(labels[j], fontsize=10)
        axes[i, 0].set_ylabel(row['label'], fontsize=9)
    fig.subplots_adjust(left=.04, right=.998, bottom=.015, top=.92, wspace=.035, hspace=.10)
    fig.savefig(OUT / f'{name}.png', dpi=220, facecolor='white')
    plt.close(fig)

summary = list(csv.DictReader((DATA / 'summary.csv').open()))
colors = ['#777777', '#354c73', '#e59b26', '#277db4', '#40a584', '#a983bd', '#ce6262']
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2))
for ax, metric, title in zip(axes, ['person_edge_fraction', 'near_background_edge_fraction'],
                           ['A. Person lines', 'B. Lines within 16 px outside the person']):
    for method, label, color in zip(METHODS, LABELS, colors):
        rows = sorted([r for r in summary if r['target'] == '0.7' and r['method'] == method], key=lambda r: int(r['canny_low']))
        ax.plot(range(3), [100 * float(r[metric]) for r in rows], 'o-', label=label, color=color, lw=1.6, ms=4)
    ax.set_xticks(range(3), ['30 / 60', '60 / 120', '90 / 180'])
    ax.set_xlabel('Canny thresholds (low / high)')
    ax.set_ylabel('Edge pixels / region pixels (%)')
    ax.set_title(title, fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(OUT / 'sketch_thresholds.pdf')
plt.close(fig)

lines = [r'\begin{table}[t]', r'\centering', r'\small', r'\begin{tabular}{lrrr}', r'\toprule',
         r'Method & Person & Near BG & Distant BG \\', r'\midrule']
for method, label in zip(METHODS, LABELS):
    row = next(r for r in summary if r['target'] == '0.5' and r['canny_low'] == '60' and r['method'] == method)
    values = [100 * float(row[k]) for k in ['person_edge_fraction', 'near_background_edge_fraction', 'distant_background_edge_fraction']]
    lines.append(label + ' & ' + ' & '.join(f'{v:.2f}' for v in values) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}',
          r'\caption{Canny edge density (\% of region pixels) at the 50\% background-smoothing target; 20 images, 16 equally weighted scene groups, thresholds 60/120. Near BG is within 16 pixels outside the person; distant BG is beyond 32 pixels. An 8-pixel image border is excluded. These are line-density measurements, not quality scores.}',
          r'\label{tab:sketch}', r'\end{table}']
(ROOT / 'report/sketch_table.tex').write_text('\n'.join(lines) + '\n')
print('Sketch figures and numerical table generated.')
