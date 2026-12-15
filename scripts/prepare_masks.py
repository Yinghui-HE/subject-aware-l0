"""Generate SAM masks and review overlays for a candidate photo list."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from subject_aware_l0.masks import generate_mask


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, default=ROOT / 'data/candidates.csv')
    parser.add_argument('--image-root', type=Path, default=ROOT)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-side', type=int, default=640)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.max_side < 2 or args.threads < 1:
        parser.error('max-side must be >=2 and threads must be positive.')
    import torch
    from segment_anything import SamPredictor, sam_model_registry
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    rows = list(csv.DictReader(args.candidates.open(newline='')))
    ids = [r['image_id'] for r in rows]
    if len(set(ids)) != len(ids) or any(Path(i).name != i or i in {'.', '..'} for i in ids):
        raise ValueError('Candidate IDs must be unique safe filenames.')
    # Load pretrained SAM ViT-B once for the batch and use evaluation mode.
    checkpoint_sha = digest(args.checkpoint)
    predictor = SamPredictor(sam_model_registry['vit_b'](checkpoint=str(args.checkpoint)))
    predictor.model.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    run = {'model': 'SAM ViT-B', 'checkpoint_sha256': checkpoint_sha,
           'torch': torch.__version__, 'device': 'cpu', 'max_side': args.max_side,
           'resize': 'OpenCV INTER_AREA', 'threads': args.threads,
           'candidate_sha256': digest(args.candidates), 'mask_review_status': 'pending',
           'purpose': 'candidate_mask_preparation_not_final_evaluation'}
    (args.output / 'run.json').write_text(json.dumps(run, indent=2)+'\n')
    for index, row in enumerate(rows):
        relative = Path(row['image_path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Image paths must be relative to image-root.')
        path = args.image_root / relative
        pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ValueError(f'Cannot read {path}')
        # Convert OpenCV BGR to SAM RGB, retaining uint8 values in [0, 255].
        image = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        # Match the resize convention in run_image.py to align masks with smoothing inputs.
        scale = min(1, args.max_side/max(h, w))
        if scale < 1:
            image = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
        # Convert normalized CSV prompts to pixel coordinates in the resized image.
        prompts = {'box_xyxy': (np.array(json.loads(row['box_normalized']))*[w,h,w,h]).tolist()}
        if row.get('points_normalized'):
            prompts['points_xy'] = (np.array(json.loads(row['points_normalized']))*[w,h]).tolist()
            prompts['point_labels'] = json.loads(row['point_labels'])
        start = perf_counter()
        # Disable gradient tracking for inference; generate_mask calls set_image and predict.
        with torch.inference_mode():
            mask, score = generate_mask(image, prompts=prompts, predictor=predictor)
        folder = args.output / row['image_id']
        folder.mkdir()
        # Save an overlay for visual review and a separate binary mask for smoothing.
        overlay = image.copy()
        overlay[mask] = np.rint(.55*image[mask] + .45*np.array([30,230,130])).astype(np.uint8)
        for name, values in [('image.png', image), ('overlay.png', overlay)]:
            if not cv2.imwrite(str(folder/name), cv2.cvtColor(values, cv2.COLOR_RGB2BGR)):
                raise OSError(f'Cannot save {folder/name}')
        if not cv2.imwrite(str(folder/'mask.png'), mask.astype(np.uint8)*255):
            raise OSError('Cannot save mask.')
        # Record prompts and hashes to trace the exact inputs, masks, and checkpoint.
        metadata = {**run, 'image_id': row['image_id'], 'scene_id': row['scene_id'],
                    'split': row['split'], 'source_image': row['image_path'],
                    'source_sha256': digest(path), 'processed_shape': list(image.shape),
                    'processed_image_sha256': digest(folder/'image.png'),
                    'mask_sha256': digest(folder/'mask.png'), 'prompts': prompts,
                    'prompt_source': 'manual box/points from displayed photo; not ground truth',
                    'sam_score': score, 'mask_fraction': float(mask.mean()),
                    'inference_seconds': perf_counter()-start, 'notes': row['notes']}
        (folder/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
        print(f'{index+1}/{len(rows)} {row["image_id"]}: score={score:.3f}, area={mask.mean():.3f}, {metadata["inference_seconds"]:.1f}s', flush=True)
    print('Finished. Review masks before registering formal experiment inputs.', flush=True)


if __name__ == '__main__':
    main()
