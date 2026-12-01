"""Audit completed artifacts against the approved member B plan."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from experiments.house_data import house_metrics
from experiments.runner import atomic_json
from tabdl.data import load_splits
from tabdl.metrics import evaluate


def review(root, require_complete=False):
    root = Path(root)
    cfg = json.loads((root / 'manifest.json').read_text())['config']
    expected = sum(len(cfg.get('train_sizes_by_model', {}).get(m, cfg['train_sizes']))
                   for m in cfg['models'])*cfg['n_splits']*cfg['n_repeats']
    records = [json.loads(p.read_text()) for p in (root / 'records').glob('*.json')]
    splits = load_splits(str(Path(cfg['split_dir']) / f'{cfg["dataset"]}.json'))
    expected_keys = {(m, run_id, len(tr) if size is None else size)
        for m in cfg['models'] for size in cfg.get('train_sizes_by_model', {}).get(m, cfg['train_sizes'])
        for run_id, (tr, _) in enumerate(splits)}
    errors = []
    keys = set()
    count = 0
    for r in records:
        key = (r['model'], r['run_id'], r['n_train'])
        if key in keys:
            errors.append(f'Duplicate record: {key}')
        keys.add(key)
        if r['model'] in cfg['models']:
            count += 1
            if key not in expected_keys:
                errors.append(f'Unexpected model/run/train size: {key}')
        pred_path = root / 'predictions' / f'{r["model"]}__{r["run_id"]:02d}__{r["n_train"]}.npz'
        if not pred_path.exists():
            errors.append(f'Missing predictions: {pred_path.name}')
            continue
        with np.load(pred_path) as p:
            outer_tr, outer_te = splits[r['run_id']]
            if not np.array_equal(p['test_idx'], outer_te):
                errors.append(f'Test indices differ from shared split: {key}')
            if not np.isin(np.concatenate([p['train_idx'], p['val_idx']]), outer_tr).all():
                errors.append(f'Train/validation outside shared outer train: {key}')
            for a, b in [('train_idx', 'val_idx'), ('train_idx', 'test_idx'), ('val_idx', 'test_idx')]:
                if np.intersect1d(p[a], p[b]).size:
                    errors.append(f'Overlapping {a}/{b}: {key}')
            if len(p['train_idx']) != r['n_fit'] or len(p['val_idx']) != r['n_val']:
                errors.append(f'Incorrect train counts: {key}')
            if len(p['train_idx'])+len(p['val_idx']) != r['n_train']:
                errors.append(f'Incorrect n_train label: {key}')
            if len(p['test_pred']) != len(p['y_test']) or len(p['val_pred']) != len(p['y_val']):
                errors.append(f'Incorrect prediction shape: {key}')
            if not np.isfinite(p['test_pred']).all() or not np.isfinite(p['val_pred']).all():
                errors.append(f'Nonfinite predictions: {key}')
            if cfg['dataset'] == 'house_sales':
                recomputed = house_metrics(p['y_test'], p['test_pred'])
            elif p['test_pred'].ndim == 2:
                proba = p['test_pred']
                recomputed = evaluate('binary' if proba.shape[1] == 2 else 'multiclass',
                                      p['y_test'], proba.argmax(1), proba)
                if not np.allclose(proba.sum(axis=1), 1, atol=1e-6):
                    errors.append(f'Probabilities do not sum to one: {key}')
            else:
                recomputed = evaluate('regression', p['y_test'], p['test_pred'])
            for metric, value in recomputed.items():
                if not np.isclose(value, r['metrics'][metric], rtol=1e-10, atol=1e-10):
                    errors.append(f'Metric mismatch {metric}: {key}')
    df = pd.read_csv(root / 'results.csv')
    if df.duplicated(['dataset', 'model', 'run_id', 'n_train', 'metric']).any():
        errors.append('Duplicate CSV rows')
    if len(df) != sum(len(r['metrics']) for r in records):
        errors.append('CSV is not synchronized with records; regenerate results.csv')
    journals = []
    for name in cfg['models']:
        if name.startswith('tabpfn'):
            continue
        for seed_run in range(cfg['n_splits']*cfg['n_repeats']) if cfg['tuning_mode'] == 'per_split' else [0]:
            trial_dir = root / 'trials' / f'{name}_{seed_run:02d}'
            n = len(list(trial_dir.glob('trial_*.json')))
            journals.append(dict(model=name, tuning_run=seed_run, completed=n, expected=cfg['n_trials']))
    complete = expected_keys.issubset(keys) and count == expected and all(j['completed'] == j['expected'] for j in journals)
    report = dict(valid=not errors, complete=complete, completed_model_runs=count,
                  expected_model_runs=expected, additional_ensemble_runs=len(records)-count,
                  trials=journals, errors=errors)
    atomic_json(root / 'review.json', report)
    print(json.dumps(report, indent=2))
    if errors or (require_complete and not complete):
        raise SystemExit(1)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--require-complete', action='store_true')
    a = p.parse_args()
    review(a.root, a.require_complete)
