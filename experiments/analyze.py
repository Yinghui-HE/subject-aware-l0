"""Summarize full-precision review outputs on shared support and fixed regions."""
from pathlib import Path
import csv,json,sys
import numpy as np,cv2
r=Path(__file__).resolve().parents[1];sys.path[:0]=[str(r/'src'),str(r/'scripts')]
from subject_aware_l0.metrics import _edge_magnitudes
from run_evaluation import write_csv,scene_mean
root=r/'experiments/results_20';rows=list(csv.DictReader((r/'experiments/manifest_20.csv').open()));records=[]
def reduction(a,b,region):
 before=_edge_magnitudes(a,region);after=_edge_magnitudes(b,region)
 return float(1-after.mean()/before.mean()) if before.size and before.mean()>0 else None
for row in rows:
 p=root/row['image_id'];result=json.loads((p/'results.json').read_text())
 image=cv2.cvtColor(cv2.imread(str(r/row['image_path'])),cv2.COLOR_BGR2RGB)/255.;mask=cv2.imread(str(r/row['mask_path']),0)>0
 dist=cv2.distanceTransform((~mask).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
 with np.load(p/'selected_outputs.npz') as arrays:
  for rec in result['selected']:
   out=arrays[f"target_{rec['target']:.2f}_{rec['method']}"]
   rec.update(subject_gradient_reduction=reduction(image,out,mask),halo_gradient_reduction=reduction(image,out,(~mask)&(dist<=16)),outer_gradient_reduction=reduction(image,out,(~mask)&(dist>16)&(dist<=32)),subject_fraction=float(mask.mean()),output_min=float(out.min()),output_max=float(out.max()))
   assert np.isfinite(out).all()
   if rec['method']=='composite_l0':assert np.array_equal(out[mask],image[mask])
   records.append(rec)
write_csv(r/'experiments/extended_metrics.csv',records)
methods=sorted({x['method'] for x in records});summary=[];coverage=[]
for target in [.5,.7]:
 subset=[x for x in records if x['target']==target];eligible={x['image_id'] for x in subset}-{x['image_id'] for x in subset if not x['matched']}
 for method in methods:
  allrows=[x for x in subset if x['method']==method];valid=[x for x in allrows if x['image_id'] in eligible]
  rec=dict(target=target,method=method,images=len(valid),scenes=len({x['scene_id'] for x in valid}),matched_images=sum(x['matched'] for x in allrows))
  for key in ['background_reduction','subject_mae','subject_gradient_reduction','boundary_mae','halo_gradient_reduction','outer_gradient_reduction']:
   rec[key]=scene_mean(valid,key)
  summary.append(rec)
 coverage.append(dict(target=target,common_images=sorted(eligible),excluded_images=sorted({x['image_id'] for x in subset}-eligible)))
write_csv(r/'experiments/summary_20.csv',summary)
(r/'experiments/coverage.json').write_text(json.dumps(coverage,indent=2))
print(json.dumps(summary,indent=2));print(json.dumps(coverage,indent=2))
