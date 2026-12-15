"""Refine flagged SAM masks using original-resolution subject crops."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from subject_aware_l0.masks import generate_mask


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def source_prompts(metadata, scale):
    """Recover full-source coordinates from full-frame or crop-run metadata."""
    if 'prompts' in metadata:
        old = metadata['prompts']
        box = np.array(old['box_xyxy']) * np.tile(scale, 2)
        points = np.array(old.get('points_xy', []), dtype=float).reshape(-1, 2) * scale
    else:
        old = metadata['prompts_in_crop_pixels']
        origin = np.array(metadata['roi_source_xyxy'][:2])
        box = np.array(old['box_xyxy']) + np.tile(origin, 2)
        points = np.array(old.get('points_xy', []), dtype=float).reshape(-1, 2) + origin
    return box, points, list(old.get('point_labels', []))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-root', type=Path, default=ROOT)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--reviews', type=Path, help='Saved parent review CSV for exact replay.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prompt-overrides', type=Path, help='Additional normalized full-image point prompts.')
    args=parser.parse_args()
    import torch
    from segment_anything import SamPredictor, sam_model_registry
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    # Reuse pretrained SAM for crop-based segmentation without updating its weights.
    predictor=SamPredictor(sam_model_registry['vit_b'](checkpoint=str(args.checkpoint)))
    predictor.model.eval()
    checkpoint_sha=digest(args.checkpoint)
    reviews=args.reviews or args.image_root/'data/mask_review.csv'
    with reviews.open(newline='') as handle:
        rows=list(csv.DictReader(handle))
    overrides=json.loads(args.prompt_overrides.read_text()) if args.prompt_overrides else {}
    args.output.mkdir(parents=True,exist_ok=False)
    # Snapshot the review table so later edits do not change the inputs for replay.
    (args.output/'input_mask_review.csv').write_bytes(reviews.read_bytes())
    (args.output/'prompt_overrides.json').write_text(json.dumps(overrides,indent=2)+'\n')
    for row in rows:
        # Reprocess only images flagged for refinement during visual review.
        if row['review_status']!='needs_refinement':continue
        previous=args.image_root/row['prompt_metadata_path']
        old=json.loads(previous.read_text())
        # Keep the checkpoint fixed to isolate the effect of changing the input crop.
        if old['checkpoint_sha256'] != checkpoint_sha:
            raise ValueError('Refinement checkpoint must match the parent run.')
        source=args.image_root/old['source_image']
        rgb=cv2.cvtColor(cv2.imread(str(source)),cv2.COLOR_BGR2RGB)
        image=cv2.cvtColor(cv2.imread(str(args.image_root/row['image_path'])),cv2.COLOR_BGR2RGB)
        h,w=rgb.shape[:2];ph,pw=image.shape[:2]
        # Map prompts from the processed image to source resolution using per-axis scales.
        scale=np.array([w/pw,h/ph])
        box, points, labels = source_prompts(old, scale)
        extra = overrides.get(row['image_id'], {})
        if extra:
            additions = np.array(extra['points_normalized']) * [w,h]
            points = np.concatenate((points, additions), axis=0)
            labels += extra['point_labels']
        # Expand each side by 20% of the box width or height to retain surrounding context.
        x0,y0,x1,y1=box;dx=(x1-x0)*.2;dy=(y1-y0)*.2
        roi=[max(0,int(x0-dx)),max(0,int(y0-dy)),min(w,int(np.ceil(x1+dx))),min(h,int(np.ceil(y1+dy)))]
        left,top,right,bottom=roi
        # Subtract the crop origin to express the box and points in crop-local coordinates.
        prompts={'box_xyxy':(box-np.array([left,top,left,top])).tolist()}
        if len(points):
            prompts['points_xy']=(points-[left,top]).tolist()
            prompts['point_labels']=labels
        # Cropping increases the subject fraction of the SAM input; results still need review.
        # Keep the processed full-image input to L0 unchanged for consistent comparisons.
        crop=np.ascontiguousarray(rgb[top:bottom,left:right])
        with torch.inference_mode():mask,score=generate_mask(crop,prompts=prompts,predictor=predictor)
        # Place the crop mask on a source-sized canvas, treating pixels outside it as background.
        full=np.zeros((h,w),np.uint8);full[top:bottom,left:right]=mask.astype(np.uint8)*255
        # Use nearest-neighbor resizing to preserve binary labels at the smoothing resolution.
        mask=cv2.resize(full,(pw,ph),interpolation=cv2.INTER_NEAREST)>0
        folder=args.output/row['image_id'];folder.mkdir()
        overlay=image.copy();overlay[mask]=np.rint(.55*image[mask]+.45*np.array([30,230,130])).astype(np.uint8)
        for name,values in [('image.png',image),('overlay.png',overlay),('sam_input_crop.png',crop)]:
            if not cv2.imwrite(str(folder/name),cv2.cvtColor(values,cv2.COLOR_RGB2BGR)):raise OSError(name)
        if not cv2.imwrite(str(folder/'mask.png'),mask.astype(np.uint8)*255):raise OSError('mask.png')
        # Record crop coordinates and parent provenance; keep the new mask pending review.
        meta={'image_id':row['image_id'],'scene_id':row['scene_id'],'split':row['split'],
              'source_image':old['source_image'],'source_sha256':digest(source),
              'processed_shape':list(image.shape),'processed_image_sha256':digest(folder/'image.png'),
              'mask_sha256':digest(folder/'mask.png'),'model':'SAM ViT-B','device':'cpu',
              'checkpoint_sha256':checkpoint_sha,'torch':torch.__version__,
              'numpy':np.__version__,'opencv':cv2.__version__,
              'segmentation_input':'original-resolution crop with 20% context around prompted box',
              'roi_source_xyxy':roi,'source_shape':list(rgb.shape),'prompts_in_crop_pixels':prompts,
              'mask_mapping':'insert into source-size zero canvas; INTER_NEAREST to processed size',
              'input_review_sha256':digest(reviews),
              'prompt_overrides':extra,
              'prompts':{'box_xyxy':(box/np.tile(scale,2)).tolist(),
                         'points_xy':(points/scale).tolist(), 'point_labels':labels},
              'previous_metadata':row['prompt_metadata_path'],'previous_metadata_sha256':digest(previous),
              'sam_score':score,'mask_review_status':'pending','mask_fraction':float(mask.mean())}
        (folder/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
        print(f'{row["image_id"]}: score={score:.3f}; mask area={mask.mean():.3f}',flush=True)


if __name__=='__main__':main()
