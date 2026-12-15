"""Publication crops from fixed, matched results; no sharpening or rescaling of color."""
from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
r=Path(__file__).resolve().parents[1];rev=r/'experiments';out=r/'report/figures'
crops=json.loads((rev/'crop_choices.json').read_text())
methods=['original','global_l0','weighted_l0_hard','weighted_l0_soft','composite_l0']
labels=['Original','Global L0','Hard L0','Soft L0','Composite L0']
for choices,name in [('ACF','climbing_details'),('BE','sport_details')]:
 rows=[next(z for z in crops if z['choice']==k) for k in choices]
 fig,axes=plt.subplots(len(rows),5,figsize=(11.6,2.15*len(rows)),squeeze=False)
 for i,row in enumerate(rows):
  p=rev/'results_20'/row['image_id']
  for j,m in enumerate(methods):
   path=p/('original.png' if m=='original' else f'target_0.70_{m}.png')
   axes[i,j].imshow(Image.open(path).crop(row['xyxy']),interpolation='nearest');axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
   for sp in axes[i,j].spines.values():sp.set_visible(False)
   if i==0:axes[i,j].set_title(labels[j],fontsize=11)
  title=row['image_id'].replace('outdoor_','').replace('_01','').replace('_',' ').title()
  axes[i,0].set_ylabel(title,fontsize=10,labelpad=7)
 fig.subplots_adjust(left=.045,right=.998,top=.93,bottom=.015,wspace=.035,hspace=.12)
 fig.savefig(out/(name+'.png'),dpi=190,facecolor='white');plt.close(fig)

from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).resolve().parents[1];rev=r/'experiments'
def read(p):return list(csv.DictReader(p.open()))
s=read(rev/'summary_20.csv');sweep=read(rev/'diagnostics/foreground_sweep.csv');pert=read(rev/'diagnostics/mask_sensitivity.csv');records=read(rev/'extended_metrics.csv')
methods=['global_l0','weighted_l0_hard','weighted_l0_soft','composite_l0','bilateral','tvl1_per_channel'];labels=['Global','Hard','Soft','Composite','Bilateral','TV-L1'];colors=['#6c7a89','#e59b26','#277db4','#40a584','#a983bd','#ce6262']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
f,axs=plt.subplots(2,2,figsize=(10.8,7.5));ax=axs[0,0];x=np.arange(6)
for offset,t in [(-.18,.5),(.18,.7)]:
 vals=[next(z for z in s if z['method']==m and float(z['target'])==t) for m in methods]
 ax.bar(x+offset,[100*float(z['subject_gradient_reduction']) for z in vals],.35,label=f'Target {t:.0%} ({vals[0]["images"]} images / {vals[0]["scenes"]} groups)')
ax.set_xticks(x,labels,rotation=20);ax.set_ylabel('Person gradient reduction (%)');ax.set_title('A. Person stylization on matched common support');ax.legend(fontsize=8)
ax=axs[0,1]
vals=[next(z for z in s if z['method']==m and float(z['target'])==.5) for m in methods]
ax.bar(x-.18,[100*float(z['halo_gradient_reduction']) for z in vals],.35,label='Background within 16 px of person')
ax.bar(x+.18,[100*float(z['background_reduction']) for z in vals],.35,label='Background beyond 32 px')
ax.set_xticks(x,labels,rotation=20);ax.set_ylabel('Gradient reduction (%)');ax.set_title('B. Exterior detail retention at the 50% target');ax.legend(fontsize=8)
ax=axs[1,0]
for id in dict.fromkeys(z['image_id'] for z in sweep):
 z=[z for z in sweep if z['image_id']==id and z['mode']=='soft'];ax.plot([float(t['rho']) for t in z],[100*float(t['subject_gradient_reduction']) for t in z],'o-',label=id.replace('outdoor_','').replace('_',' '))
ax.set_xticks([.05,.2,.4]);ax.set_xlabel('Foreground/background penalty ratio');ax.set_ylabel('Person gradient reduction (%)');ax.set_title('C. Fixed background lambda=0.02, soft radius=16');ax.legend(fontsize=8)
ax=axs[1,1]
for offset,perturb in [(-.18,'eroded_3px'),(.18,'dilated_3px')]:
 ax.bar(np.arange(3)+offset,[np.mean([float(z['output_change_boundary_mae']) for z in pert if z['method']==m and z['perturbation']==perturb]) for m in ['hard','soft','composite']],.35,label=perturb.replace('_',' '))
ax.set_xticks(np.arange(3),['Hard','Soft','Composite']);ax.set_ylabel('Change from own baseline: boundary RGB MAE');ax.set_title('D. Mask sensitivity: four illustrative images');ax.legend(fontsize=8)

f.text(.03,.012,'Metrics are proxies, not aesthetic scores. A/B use equal scene weighting and common images across all six methods. C/D use four selected scenes.\nD holds the original evaluation mask fixed. A 3-pixel perturbation changes small-person mask area substantially; this is not annotation accuracy.',fontsize=9)
f.tight_layout(rect=[0,.07,1,1]);f.savefig(out/'expanded_analysis.pdf');plt.close(f)

rows=list(csv.DictReader((rev/'manifest_20.csv').open()))
f,axes=plt.subplots(4,5,figsize=(10.6,10.2))
for ax,row in zip(axes.flat,rows):
 ax.imshow(Image.open(r/row['image_path']));ax.axis('off');ax.set_title(row['image_id'].replace('outdoor_','').replace('_',' '),fontsize=7.5)
f.subplots_adjust(wspace=.07,hspace=.15,left=.01,right=.99,top=.97,bottom=.01);f.savefig(out/'dataset_20.jpg',dpi=160);plt.close(f)
methods=['original','global_l0','weighted_l0_hard','weighted_l0_soft','composite_l0','bilateral','tvl1_per_channel']
f,axes=plt.subplots(2,7,figsize=(11.6,6.1))
for i,id in enumerate(['outdoor_whiskey_rail_01','ski_01']):
 for j,m in enumerate(methods):
  p=rev/'results_20'/id/('original.png' if m=='original' else f'target_0.70_{m}.png')
  axes[i,j].imshow(Image.open(p));axes[i,j].axis('off')
  if i==0:axes[i,j].set_title(['Original','Global','Hard','Soft','Composite','Bilateral','TV-L1'][j],fontsize=10)
f.subplots_adjust(left=.005,right=.995,top=.96,bottom=.01,wspace=.025,hspace=.05);f.savefig(out/'six_methods.png',dpi=160);plt.close(f)

import html
gallery=rev/'gallery';gallery.mkdir(exist_ok=True);blocks=[]
for row in rows:
 id=row['image_id'];fig,axs=plt.subplots(1,7,figsize=(14,4))
 for j,m in enumerate(methods):
  path=rev/'results_20'/id/('original.png' if m=='original' else f'target_0.50_{m}.png')
  axs[j].imshow(Image.open(path));axs[j].axis('off');axs[j].set_title(['Original','Global','Hard','Soft','Composite','Bilateral','TV-L1'][j],fontsize=11)
 fig.tight_layout();fig.savefig(gallery/(id+'.jpg'),dpi=110);plt.close(fig)
 blocks.append(f'<h2>{html.escape(id)}</h2><img src="{id}.jpg" style="max-width:100%">')
(gallery/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>20-image comparisons</title><h1>20-image comparisons</h1><p>50% background target; rho=0.2; radius=16px. All methods satisfy matching tolerance.</p>'+''.join(blocks))
