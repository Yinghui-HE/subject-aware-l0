"""Exploratory foreground-control and mask-perturbation diagnostics."""
from pathlib import Path
import csv,json,sys,time
import cv2,numpy as np
r=Path(__file__).resolve().parents[1];sys.path[:0]=[str(r/'src'),str(r/'scripts')]
from subject_aware_l0.l0 import smooth
from subject_aware_l0.weights import protection_map,penalty_map
from subject_aware_l0.baselines import composite
from subject_aware_l0.metrics import measure,_edge_magnitudes
from run_evaluation import save_rgb,write_csv
cv2.setNumThreads(1)
rows={x['image_id']:x for x in csv.DictReader((r/'experiments/manifest_20.csv').open())}
c=json.loads((r/'experiments/config_20.json').read_text());root=r/'experiments/diagnostics';root.mkdir(parents=True,exist_ok=True)
ids=['outdoor_whiskey_rail_01','indoor_blue_01','ski_01','outdoor_throng_01']
records=[];perturb=[]
def reduction(a,b,region):
 x=_edge_magnitudes(a,region);y=_edge_magnitudes(b,region)
 return float(1-y.mean()/x.mean()) if x.size and x.mean()>0 else None
for id in ids:
 row=rows[id];img=cv2.cvtColor(cv2.imread(str(r/row['image_path'])),cv2.COLOR_BGR2RGB)/255.;mask=cv2.imread(str(r/row['mask_path']),0)>0
 p=root/id;p.mkdir(exist_ok=True);bg=.02;g=smooth(img,bg);save_rgb(p/'global.png',g);save_rgb(p/'original.png',img)
 alpha=protection_map(mask,mode='soft',radius_px=16);comp=composite(img,g,alpha);save_rgb(p/'composite.png',comp)
 outputs={}
 for rho in [.05,.2,.4]:
  for mode in ['hard','soft']:
   start=time.perf_counter();pro=protection_map(mask,mode=mode,radius_px=16);weights=penalty_map(pro,lambda_foreground=rho*bg,lambda_background=bg)
   out=smooth(img,weights,beta_init=2*bg);elapsed=time.perf_counter()-start
   save_rgb(p/f'{mode}_rho_{rho:.2f}.png',out);outputs[mode,rho]=out
   met=measure(img,out,mask=mask,settings=c['metrics'])
   records.append(dict(image_id=id,mode=mode,rho=rho,lambda_bg=bg,lambda_fg=rho*bg,subject_mae=met['subject']['mae'],subject_gradient_reduction=reduction(img,out,mask),background_reduction=met['background_detail']['gradient_reduction'],seconds=elapsed))
 for name,perturbed in [('eroded_3px',cv2.erode(mask.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))>0),('dilated_3px',cv2.dilate(mask.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))>0)]:
  cv2.imwrite(str(p/(name+'_mask.png')),perturbed.astype('uint8')*255)
  for mode in ['hard','soft','composite']:
   pro=protection_map(perturbed,mode='soft' if mode=='composite' else mode,radius_px=16)
   out=composite(img,g,pro) if mode=='composite' else smooth(img,penalty_map(pro,lambda_foreground=.2*bg,lambda_background=bg),beta_init=2*bg)
   ref=comp if mode=='composite' else outputs[mode,.2]
   met=measure(img,out,mask=mask,settings=c['metrics'])
   inside=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
   outside=cv2.distanceTransform((~mask).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
   band=(mask & (inside<=8)) | (~mask & (outside<=8))
   diff_subject=float(np.abs(out[mask]-ref[mask]).mean());diff_boundary=float(np.abs(out[band]-ref[band]).mean())
   save_rgb(p/f'{name}_{mode}.png',out)
   perturb.append(dict(image_id=id,perturbation=name,method=mode,mask_area_change=float(perturbed.sum()/mask.sum()-1),subject_mae=met['subject']['mae'],output_change_subject_mae=diff_subject,output_change_boundary_mae=diff_boundary,background_reduction=met['background_detail']['gradient_reduction']))
 print('Diagnostics complete:',id,flush=True)
write_csv(root/'foreground_sweep.csv',records);write_csv(root/'mask_sensitivity.csv',perturb)
(root/'protocol.json').write_text(json.dumps(dict(lambda_bg=.02,ratios=[.05,.2,.4],radius=16,perturbation='OpenCV elliptical 7x7 erosion/dilation (3-pixel radius)',evaluation_mask='unchanged original mask for every perturbation',image_ids=ids,note='Four illustrative scenes; synthetic mask perturbations, not ground-truth segmentation accuracy or independent evaluation.'),indent=2))
