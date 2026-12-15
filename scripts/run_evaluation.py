"""Reproducible six-method grids and background-only strength calibration."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from subject_aware_l0.baselines import bilateral, composite, tvl1_per_channel
from subject_aware_l0.l0 import smooth
from subject_aware_l0.metrics import measure
from subject_aware_l0.weights import penalty_map, protection_map
from run_experiments import read_manifest


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def closest(records, target):
    """Choose using background reduction alone; grid order resolves ties."""
    valid = [r for r in records if r['background_reduction'] is not None
             and np.isfinite(r['background_reduction'])]
    return min(valid, key=lambda r: abs(r['background_reduction'] - target)) if valid else None


def scene_mean(rows, key):
    """Average images within a scene, then give each scene equal weight."""
    groups = {}
    for row in rows:
        if row.get(key) is not None:
            groups.setdefault(row['scene_id'], []).append(row[key])
    return float(np.mean([np.mean(values) for values in groups.values()])) if groups else None


def save_rgb(path, values):
    pixels = np.rint(np.clip(values, 0, 1) * 255).astype('uint8')
    if not cv2.imwrite(str(path), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
        raise OSError(path)


def write_csv(path, records):
    if records:
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)


def evaluate(row, config, folder, cache=None):
    image_path, mask_path = (ROOT / row[k] for k in ('image_path', 'mask_path'))
    image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB).astype(float) / 255
    mask = cv2.imread(str(mask_path), 0) > 0
    metadata = json.loads((ROOT / row['prompt_path']).read_text())
    if digest(image_path) != metadata['processed_image_sha256'] or digest(mask_path) != metadata['mask_sha256']:
        raise ValueError('Frozen input changed: ' + row['image_id'])
    folder.mkdir(exist_ok=False)
    records, arrays = [], {}
    protection = {mode: protection_map(mask, mode=mode, radius_px=config['soft_radius_px'])
                  for mode in ('hard', 'soft')}

    def run(method, parameters, operation, kind='core'):
        started = perf_counter()
        output = operation()
        elapsed = perf_counter() - started
        if output.shape != image.shape or not np.isfinite(output).all():
            raise ValueError('Nonfinite or misaligned output.')
        metrics = measure(image, output, mask=mask, settings=config['metrics'])
        number = len(records)
        record = dict(image_id=row['image_id'], scene_id=row['scene_id'], split=row['split'],
                      method=method, kind=kind, candidate=number, parameters=json.dumps(parameters, sort_keys=True),
                      background_reduction=metrics['background_detail']['gradient_reduction'],
                      subject_mae=metrics['subject']['mae'], boundary_mae=metrics['boundary']['mae'],
                      border_mae=metrics['image_border']['mae'], seconds=elapsed)
        records.append(record)
        if kind == 'core':
            arrays[number] = output
        return output

    common = dict(kappa=config['kappa'], beta_max=config['beta_max'])
    if cache:
        previous = json.loads((cache/row['image_id']/'results.json').read_text())
        if previous['input_sha256'] != digest(image_path) or previous['mask_sha256'] != digest(mask_path):
            raise ValueError('Cached inputs changed.')
        records.extend(previous['records'])
        with np.load(cache/row['image_id']/'selected_outputs.npz') as stored:
            for r in previous['selected']:
                arrays[r['candidate']] = stored[f"target_{r['target']:.2f}_{r['method']}"]
    for lam in ([] if cache else config['lambda_grid']):
        global_output = run('global_l0', {'lambda': lam}, lambda: smooth(image, lam, **common))
        for mode in ('hard', 'soft'):
            weights = penalty_map(protection[mode], lambda_foreground=lam*config['foreground_ratio'], lambda_background=lam)
            run('weighted_l0_'+mode, {'lambda_background': lam, 'foreground_ratio': config['foreground_ratio'],
                                     'radius': 0 if mode == 'hard' else config['soft_radius_px']},
                lambda: smooth(image, weights, beta_init=2*lam, **common))
        run('composite_l0', {'lambda': lam, 'radius': config['soft_radius_px']},
            lambda: composite(image, global_output, protection['soft']))
    for color in ([] if cache else config['bilateral']['sigma_colors']):
        parameters = dict(diameter=config['bilateral']['diameter'], sigma_space=config['bilateral']['sigma_space'], sigma_color=color)
        run('bilateral', parameters, lambda: bilateral(image, **parameters))
    for fidelity in ([] if cache else config['tvl1']['fidelities']):
        parameters = dict(fidelity=fidelity, iterations=config['tvl1']['iterations'])
        run('tvl1_per_channel', parameters, lambda: tvl1_per_channel(image, **parameters))

    # Refine a parameter bracket using only the background metric. A missing
    # bracket is retained as unmatched instead of extrapolating after inspection.
    for target in config['targets']:
        for method, key in [('global_l0', 'lambda'), ('bilateral', 'sigma_color'), ('tvl1_per_channel', 'fidelity')]:
            for _ in range(config['calibration_steps']):
                candidates = [r for r in records if r['method'] == method]
                best = closest(candidates, target)
                if abs(best['background_reduction']-target) <= config['calibration_goal_gap']:
                    break
                ordered = sorted(candidates, key=lambda r: json.loads(r['parameters'])[key])
                brackets = [(a,b) for a,b in zip(ordered, ordered[1:])
                            if (a['background_reduction']-target)*(b['background_reduction']-target) < 0]
                if not brackets:
                    break
                a,b = min(brackets, key=lambda pair: sum(abs(r['background_reduction']-target) for r in pair))
                parameters = json.loads(a['parameters'])
                parameters[key] = float(np.sqrt(parameters[key]*json.loads(b['parameters'])[key]))
                if method == 'global_l0':
                    lam = parameters[key]
                    global_output = run(method, parameters, lambda: smooth(image, lam, **common))
                    for mode in ('hard','soft'):
                        weights = penalty_map(protection[mode],lambda_foreground=lam*config['foreground_ratio'],lambda_background=lam)
                        run('weighted_l0_'+mode, {'lambda_background':lam,'foreground_ratio':config['foreground_ratio'],
                            'radius':0 if mode=='hard' else config['soft_radius_px']},
                            lambda: smooth(image,weights,beta_init=2*lam,**common))
                    run('composite_l0',{'lambda':lam,'radius':config['soft_radius_px']},
                        lambda: composite(image,global_output,protection['soft']))
                elif method == 'bilateral':
                    run(method,parameters,lambda: bilateral(image,**parameters))
                else:
                    run(method,parameters,lambda: tvl1_per_channel(image,**parameters))
    selected = []
    methods = list(dict.fromkeys(r['method'] for r in records if r['kind']=='core'))
    for target in config['targets']:
        for method in methods:
            best = closest([r for r in records if r['method'] == method], target)
            if best is None:
                raise ValueError('Undefined background detail on ' + row['image_id'])
            gap = abs(best['background_reduction'] - target)
            selected.append({**best, 'target': target, 'match_gap': gap, 'matched': gap <= config['match_tolerance']})
            name = f'target_{target:.2f}_{method}'
            save_rgb(folder / (name+'.png'), arrays[best['candidate']])
    # Only selected full-precision arrays are retained; all grid settings/metrics are saved.
    np.savez_compressed(folder/'selected_outputs.npz', **{
        f"target_{r['target']:.2f}_{r['method']}": arrays[r['candidate']] for r in selected})
    arrays.clear()
    if row['split'] == 'dev' and not cache:
        ablation = config['development_ablation']; lam = ablation['lambda_background']
        for ratio in ablation['foreground_ratios']:
            for radius in [0, *ablation['soft_radii_px']]:
                alpha = protection_map(mask, mode='soft' if radius else 'hard', radius_px=max(1, radius))
                weights = penalty_map(alpha, lambda_foreground=lam*ratio, lambda_background=lam)
                run('protection_ablation', {'lambda_background': lam, 'foreground_ratio': ratio, 'radius': radius},
                    lambda: smooth(image, weights, beta_init=2*lam, **common), kind='ablation')
    save_rgb(folder/'original.png', image)
    for name in ('mask.png', 'overlay.png'):
        source = image_path.with_name(name)
        if source.exists():
            (folder/name).write_bytes(source.read_bytes())
    result = dict(inputs={k: row[k] for k in ('image_path', 'mask_path', 'prompt_path')},
                  input_sha256=digest(image_path), mask_sha256=digest(mask_path), records=records, selected=selected)
    (folder/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(f"{row['image_id']}: {len(records)} grid/ablation outputs; {sum(r['matched'] for r in selected)}/{len(selected)} selections within tolerance", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT/'data/manifest.csv')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/evaluation.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['dev', 'eval', 'all'], default='all')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--grid-cache', type=Path, help='Reuse a completed compatible grid run; input and settings hashes are checked.')
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    rows = [r for r in rows if args.split == 'all' or r['split'] == args.split]
    if not rows:
        raise ValueError('No input rows.')
    config = json.loads(args.config.read_text())
    if args.grid_cache:
        cached = json.loads((args.grid_cache/'run.json').read_text())
        if cached['status'] != 'completed':
            raise ValueError('Grid cache must be complete.')
        for key in ('targets','lambda_grid','foreground_ratio','soft_radius_px','kappa','beta_max','bilateral','tvl1','metrics','development_ablation'):
            if cached['config'][key] != config[key]:
                raise ValueError('Grid settings changed: '+key)
        for name, expected in cached['identity']['code_sha256'].items():
            if name.startswith('src/') and digest(ROOT/name) != expected:
                raise ValueError('Cached numerical implementation changed.')
    identity = dict(config_sha256=digest(args.config), manifest_sha256=digest(args.manifest), split=args.split,
                    code_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__), *sorted((ROOT/'src/subject_aware_l0').glob('*.py'))]})
    run_path = args.output/'run.json'
    if args.output.exists():
        if not args.resume or json.loads(run_path.read_text())['identity'] != identity:
            raise ValueError('Output exists or inputs/code changed; use a fresh output directory.')
    else:
        args.output.mkdir(parents=True)
        run_path.write_text(json.dumps(dict(identity=identity, config=config,
            environment=dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__), status='running'), indent=2)+'\n')
    all_records, all_selected = [], []
    for row in rows:
        folder=args.output/row['image_id']; saved=folder/'results.json'
        result=json.loads(saved.read_text()) if saved.exists() else evaluate(row,config,folder,args.grid_cache)
        all_records.extend(result['records']);all_selected.extend(result['selected'])
        write_csv(args.output/'grid_metrics.csv',all_records)
        write_csv(args.output/'matched_metrics.csv',all_selected)
    summaries=[]
    for split in sorted({r['split'] for r in all_selected}):
        for target in config['targets']:
            subset=[r for r in all_selected if r['split']==split and r['target']==target]
            # Shared-image support avoids comparing different subsets for different methods.
            eligible={r['image_id'] for r in subset}
            eligible-={r['image_id'] for r in subset if not r['matched']}
            for method in sorted({r['method'] for r in subset}):
                valid=[r for r in subset if r['method']==method and r['image_id'] in eligible]
                summaries.append(dict(split=split,target=target,method=method,images=len(valid),
                    scenes=len({r['scene_id'] for r in valid}),subject_mae=scene_mean(valid,'subject_mae'),
                    background_reduction=scene_mean(valid,'background_reduction'),boundary_mae=scene_mean(valid,'boundary_mae')))
    write_csv(args.output/'summary_common_support.csv',summaries)
    run=json.loads(run_path.read_text());run.update(status='completed',image_count=len(rows),grid_outputs=len(all_records),selected_outputs=len(all_selected))
    run_path.write_text(json.dumps(run,indent=2)+'\n')
    print('Completed. Check match coverage before interpreting comparisons.',flush=True)


if __name__ == '__main__':
    main()
