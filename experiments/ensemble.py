"""Fit convex ensemble weights on validation predictions; test is evaluation only."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import minimize
from .house_data import house_metrics
from .runner import atomic_json, export_csv


def convex_weights(y, predictions):
    matrix = np.column_stack(predictions)
    if not np.isfinite(matrix).all():
        raise ValueError('Non-finite ensemble member prediction')
    n = matrix.shape[1]
    result = minimize(lambda w: np.mean((matrix @ w - y)**2), np.full(n, 1/n),
                      method='SLSQP', bounds=[(0, 1)]*n,
                      constraints={'type': 'eq', 'fun': lambda w: w.sum()-1},
                      options={'ftol': 1e-12, 'maxiter': 500})
    if not result.success:
        raise RuntimeError(f'Weight optimization failed: {result.message}')
    weights = np.clip(result.x, 0, 1)
    return weights / weights.sum()


def run(root, members, max_runs=None):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest['config']['dataset'] != 'house_sales':
        raise ValueError('This ensemble is defined for log-price regression on House only')
    if len(members) < 2 or len(members) != len(set(members)):
        raise ValueError('Choose at least two distinct members, before inspecting test results')
    member_records = {}
    for p in (root / 'records').glob('*.json'):
        r = json.loads(p.read_text())
        if r['model'] in members:
            member_records[(r['model'], r['run_id'], r['n_train'])] = r
    expected = {(r['run_id'], r['n_train']) for r in member_records.values()}
    if max_runs is not None:
        if max_runs < 1:
            raise ValueError('max_runs must be positive')
        expected = {(run_id, n) for run_id, n in expected if run_id < max_runs}
    if not expected:
        raise ValueError('No member results available')
    for run_id, n_train in sorted(expected):
        missing = [m for m in members if (m, run_id, n_train) not in member_records]
        if missing:
            raise ValueError(f'Missing members for run {run_id}, n_train={n_train}: {missing}')
        artifacts = []
        records = []
        for m in members:
            p = root / 'predictions' / f'{m}__{run_id:02d}__{n_train}.npz'
            with np.load(p) as f:
                artifacts.append({k: f[k] for k in f.files})
            records.append(member_records[(m, run_id, n_train)])
        first = artifacts[0]
        for item in artifacts[1:]:
            for key in ['train_idx', 'val_idx', 'test_idx', 'y_val', 'y_test']:
                if not np.array_equal(first[key], item[key]):
                    raise ValueError(f'Ensemble members do not share {key}')
        for strategy in ['mean', 'weighted']:
            # Name encodes members so a different ensemble cannot overwrite previous results.
            name = f'ensemble_{strategy}__' + '+'.join(members)
            key = f'{name}__{run_id:02d}__{n_train}'
            record_path = root / 'records' / f'{key}.json'
            prediction_path = root / 'predictions' / f'{key}.npz'
            if record_path.exists() and prediction_path.exists():
                continue
            t = time.perf_counter()
            weights = np.full(len(members), 1/len(members)) if strategy == 'mean' else convex_weights(
                first['y_val'], [a['val_pred'] for a in artifacts])
            weight_time = time.perf_counter()-t
            t = time.perf_counter()
            pred = np.column_stack([a['test_pred'] for a in artifacts]) @ weights
            combine_time = time.perf_counter()-t
            val_pred = np.column_stack([a['val_pred'] for a in artifacts]) @ weights
            tmp = prediction_path.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f, train_idx=first['train_idx'], val_idx=first['val_idx'],
                    test_idx=first['test_idx'], y_val=first['y_val'], y_test=first['y_test'],
                    val_pred=val_pred, test_pred=pred)
            tmp.replace(prediction_path)
            metrics = house_metrics(first['y_test'], pred)
            atomic_json(record_path, dict(dataset='house_sales', model=name, run_id=run_id,
                n_train=n_train, n_fit=records[0]['n_fit'], n_val=records[0]['n_val'],
                n_test=len(first['test_idx']), params=dict(members=members, weights=weights.tolist()),
                metrics=metrics, train_time=sum(r['train_time'] for r in records)+weight_time,
                infer_time=sum(r['infer_time'] for r in records)+combine_time,
                tune_time=sum(r['tune_time'] for r in records),
                timing_note='Sum of member costs, plus weight fitting/combination; not a new end-to-end timing run'))
            print(name, run_id, n_train, metrics, flush=True)
    export_csv(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--members', nargs='+', default=['catboost', 'ft_transformer', 'mlp_ple'])
    p.add_argument('--max-runs', type=int, help='Audit a completed prefix of splits before the full experiment ends')
    a = p.parse_args()
    run(a.root, a.members, a.max_runs)
