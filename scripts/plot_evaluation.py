"""Make report figures from saved measurements and selected outputs."""
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT/'report/figures'
METHODS = ['global_l0','weighted_l0_hard','weighted_l0_soft','composite_l0','bilateral','tvl1_per_channel']
LABELS = ['Global L0','Hard L0','Soft L0','Composite L0','Bilateral','TV-L1']
COLORS = ['#6c757d','#377eb8','#238b45','#984ea3','#e68613','#d94841']


def records(path):
    return list(csv.DictReader(path.open()))


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    evaluation=ROOT/'outputs/evaluation_eval'
    summary=records(evaluation/'summary_common_support.csv')
    upper=max(float(row['subject_mae']) for row in summary)*1.1
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for ax,target in zip(axes,[.5,.7]):
        subset={r['method']:r for r in summary if float(r['target'])==target}
        for method,label,color in zip(METHODS,LABELS,COLORS):
            row=subset[method]
            ax.scatter(100*float(row['background_reduction']),float(row['subject_mae']),label=label,color=color,s=50)
        example=next(iter(subset.values()))
        ax.set_title(f"Target {target:.0%}: {example['images']} images / {example['scenes']} scenes")
        ax.set(xlabel='Background gradient reduction (%)',ylabel='Subject RGB MAE',ylim=(-.003,upper))
        ax.grid(alpha=.15)
    axes[1].legend(fontsize=8,loc='upper left',bbox_to_anchor=(1,1))
    fig.savefig(FIGURES/'strength_tradeoff.pdf');fig.savefig(FIGURES/'strength_tradeoff.png',dpi=180);plt.close(fig)

    dev=records(ROOT/'outputs/evaluation_dev_calibrated/grid_metrics.csv')
    fig,ax=plt.subplots(figsize=(5,3.2),layout='constrained')
    for ratio,color in zip([0,.05,.2],['#377eb8','#238b45','#e68613']):
        means=[]
        for radius in [0,8,16,32]:
            subset=[r for r in dev if r['kind']=='ablation' and json.loads(r['parameters'])['foreground_ratio']==ratio
                    and json.loads(r['parameters'])['radius']==radius]
            means.append(np.mean([float(r['subject_mae']) for r in subset]))
        ax.plot([0,8,16,32],means,'o-',label=f'Foreground/background ratio = {ratio:g}',color=color)
    ax.set(xlabel='Exterior halo radius (pixels; 0 = hard)',ylabel='Mean subject RGB MAE',xticks=[0,8,16,32])
    ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.savefig(FIGURES/'protection_ablation.pdf');fig.savefig(FIGURES/'protection_ablation.png',dpi=180);plt.close(fig)

    examples=[('evaluation_dev_calibrated','outdoor_whiskey_rail_01',(155,25,470,380)),
              ('evaluation_eval','ski_01',(217,370,330,575))]
    fig,axes=plt.subplots(2,7,figsize=(14,6),layout='constrained')
    for row,(run,name,box) in enumerate(examples):
        folder=ROOT/'outputs'/run/name
        selected=json.loads((folder/'results.json').read_text())['selected']
        assert all(x['matched'] for x in selected if x['target']==.7)
        for col,method in enumerate(['original',*METHODS]):
            path=folder/('original.png' if method=='original' else f'target_0.70_{method}.png')
            axes[row,col].imshow(Image.open(path).crop(box));axes[row,col].axis('off')
            if row==0:axes[row,col].set_title(['Original',*LABELS][col],fontsize=10)
    fig.savefig(FIGURES/'visual_comparison.png',dpi=220);plt.close(fig)

    # Illustrative boundary crops at existing matched strengths, without retuning.
    boundary_examples = [('outdoor_mtb_whistler_02', (180,326,280,426), 'Mountain biking'),
                         ('indoor_blue_01', (185,124,285,224), 'Indoor climbing')]
    boundary_methods = ['weighted_l0_hard','weighted_l0_soft','composite_l0']
    fig,axes=plt.subplots(2,5,figsize=(10,4.5),layout='constrained')
    for row,(name,box,label) in enumerate(boundary_examples):
        folder=ROOT/'outputs/evaluation_dev_calibrated'/name
        selected=json.loads((folder/'results.json').read_text())['selected']
        assert all(x['matched'] for x in selected if x['target']==.7 and x['method'] in boundary_methods)
        for col,method in enumerate(['original','overlay',*boundary_methods]):
            path=folder/(method+'.png' if col<2 else f'target_0.70_{method}.png')
            axes[row,col].imshow(Image.open(path).crop(box),interpolation='nearest')
            axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
            if row==0:axes[row,col].set_title(['Original','Person mask','Hard L0','Soft L0','Composite L0'][col],fontsize=10)
            if col==0:axes[row,col].set_ylabel(label,fontsize=9)
    fig.savefig(FIGURES/'boundary_comparison.png',dpi=220);plt.close(fig)

    # Include every selected image in a local gallery, with explicit match flags.
    sections=[]
    manifest=records(ROOT/'data/manifest.csv')
    for row in manifest:
        run='evaluation_dev_calibrated' if row['split']=='dev' else 'evaluation_eval'
        folder=ROOT/'outputs'/run/row['image_id'];result=json.loads((folder/'results.json').read_text())
        panels=[]
        for target in [.5,.7]:
            for method,label in zip(METHODS,LABELS):
                metric=next(x for x in result['selected'] if x['method']==method and x['target']==target)
                source=f"../{run}/{row['image_id']}/target_{target:.2f}_{method}.png"
                caption=f"{label}; target {target:.0%}; actual {metric['background_reduction']:.1%}"+('' if metric['matched'] else ' — UNMATCHED')
                panels.append(f'<figure><a href="{source}"><img loading="lazy" src="{source}"></a><figcaption>{html.escape(caption)}</figcaption></figure>')
        context = ''.join(
            f'<a href="../{run}/{row["image_id"]}/{filename}">{label}</a>'
            for filename, label in [('original.png', 'Original'), ('overlay.png', 'Mask overlay')])
        sections.append(f"<h2>{html.escape(row['image_id'])} ({row['split']})</h2><p>{context}</p><div class='grid'>{''.join(panels)}</div>")
    dest=ROOT/'outputs/evaluation_review';dest.mkdir(exist_ok=True)
    (dest/'index.html').write_text("<!doctype html><meta charset='utf-8'><title>Sports smoothing evaluation</title><style>body{font:14px system-ui;margin:24px;background:#f5f5f5}.grid{display:grid;grid-template-columns:repeat(6,1fr);gap:8px}figure{margin:0;background:white;padding:8px}img{width:100%;height:300px;object-fit:contain}h2{margin-top:40px}p a{margin-right:18px}</style><h1>Six-method comparison</h1><p>Click an image for full resolution. First row: 50% target; second: 70%. Unmatched results are not included in common-support comparisons. Masks are imperfect; composite subject error is zero by construction.</p>"+''.join(sections))
    print('Saved four report figures and an all-image review gallery.')


if __name__=='__main__':
    main()
