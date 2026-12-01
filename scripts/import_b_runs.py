"""Import only runs whose data, protocol and per-model device match exactly."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.runner import run, model_device, model_fixed, export_csv, atomic_json


def import_runs(source, config, models, skip_existing=False):
    source = Path(source)
    cfg = json.loads(Path(config).read_text())
    run(cfg, max_runs=0)
    target = Path(cfg['out'])
    old_manifest = json.loads((source / 'manifest.json').read_text())
    new_manifest = json.loads((target / 'manifest.json').read_text())
    if old_manifest['fingerprint'] != new_manifest['fingerprint']:
        raise ValueError('Dataset fingerprint differs')
    for key in ['platform', 'processor', 'python']:
        if old_manifest['environment'][key] != new_manifest['environment'][key]:
            raise ValueError(f'Environment differs: {key}')
    for key in ['dataset', 'n_splits', 'n_repeats', 'seed', 'split_dir', 'tuning_mode', 'n_trials',
                'val_fraction', 'house_source_scale', 'threads']:
        if old_manifest['config'][key] != cfg[key]:
            raise ValueError(f'Protocol differs: {key}')
    for name in models:
        if name not in old_manifest['config']['models'] or name not in cfg['models']:
            raise ValueError(f'Model not declared by both configurations: {name}')
        if model_device(name, old_manifest['config']) != model_device(name, cfg):
            raise ValueError(f'Model device differs: {name}')
        if model_fixed(name, old_manifest['config']) != model_fixed(name, cfg):
            raise ValueError(f'Model training settings differ: {name}')
    for package, version in old_manifest['environment']['libraries'].items():
        if package == 'tabpfn' and not any(n.startswith('tabpfn') for n in models):
            continue
        if new_manifest['environment']['libraries'].get(package) != version:
            raise ValueError(f'Package version differs: {package}')
    provenance = dict(source=str(source), manifest_sha256=hashlib.sha256((source / 'manifest.json').read_bytes()).hexdigest())
    atomic_json(target / 'provenance' / f'{provenance["manifest_sha256"]}.json', old_manifest)
    count = 0
    for path in (source / 'records').glob('*.json'):
        r = json.loads(path.read_text())
        if r['model'] not in models:
            continue
        allowed_sizes = cfg.get('train_sizes_by_model', {}).get(r['model'], cfg['train_sizes'])
        # Imported run must be a requested size; full has one-row fold-size variation.
        source_sizes = old_manifest['config'].get('train_sizes_by_model', {}).get(r['model'], old_manifest['config']['train_sizes'])
        source_label = r['n_train'] if r['n_train'] in source_sizes else None
        if source_label not in allowed_sizes:
            continue
        pred = source / 'predictions' / f'{path.stem}.npz'
        if not pred.exists():
            raise ValueError(f'Missing predictions for {path.name}')
        destination = target / 'records' / path.name
        if destination.exists():
            if skip_existing:
                existing = json.loads(destination.read_text())
                for key in ['params', 'n_fit', 'n_val', 'n_train', 'run_id', 'model']:
                    if existing[key] != r[key]:
                        raise ValueError(f'Existing record differs in {key}: {destination}')
                if set(existing['metrics']) != set(r['metrics']) or not all(
                    np.isclose(existing['metrics'][k], v, rtol=1e-10, atol=1e-10)
                    for k, v in r['metrics'].items()):
                    raise ValueError(f'Existing metrics differ: {destination}')
                target_prediction = target / 'predictions' / pred.name
                if not target_prediction.exists():
                    shutil.copy2(pred, target_prediction)
                continue
            raise ValueError(f'Refuse to overwrite existing record: {destination}')
        shutil.copy2(pred, target / 'predictions' / pred.name)
        r['provenance'] = provenance
        r['device'] = model_device(r['model'], cfg)
        atomic_json(destination, r)
        count += 1
    for name in models:
        for folder in (source / 'trials').glob(f'{name}_*'):
            if not folder.name[len(name)+1:].isdigit():
                continue
            shutil.copytree(folder, target / 'trials' / folder.name, dirs_exist_ok=True)
    export_csv(target)
    print(f'Imported {count} compatible model runs; provenance recorded in every imported record.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--models', nargs='+', required=True)
    p.add_argument('--skip-existing', action='store_true')
    a = p.parse_args()
    import_runs(a.source, a.config, a.models, a.skip_existing)
