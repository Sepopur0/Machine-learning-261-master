"""Unified resumable experiments, with a frozen manifest and atomic run records."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import numpy as np
import pandas as pd
import optuna
import torch
from sklearn.metrics import mean_squared_error, log_loss
from tabdl.data import make_splits, load_splits, train_val_split
from tabdl.metrics import evaluate
from tabdl.tune import suggest as suggest_dl
from tabgbdt.tune import suggest as suggest_gbdt
from tabgbdt.models import MODEL_NAMES as GBDT_NAMES
from .house_data import load_cached, fingerprint, HouseTarget, house_metrics
from .models import get_model, MODEL_NAMES
from .feature_subsets import select_features


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def nested_subset(indices, n, seed):
    """Nested permutations: the first k rows are shared by larger train sizes."""
    if n is not None and n < 10:
        raise ValueError('Train size must be at least 10')
    order = np.random.RandomState(seed).permutation(indices)
    return order if n is None else order[:min(n, len(order))]


def shared_splits(ds, n_splits, n_repeats, seed, directory='splits'):
    path = Path(directory) / f'{ds.name}.json'
    identity_path = path.with_suffix('.metadata.json')
    identity = dict(fingerprint=fingerprint(ds), n_splits=n_splits, n_repeats=n_repeats, seed=seed)
    if path.exists():
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError(f'{path}: split metadata differs; choose another --split-dir')
        splits = load_splits(str(path))
        if len(splits) != n_splits * n_repeats:
            raise ValueError(f'{path}: expected {n_splits*n_repeats} splits, found {len(splits)}')
    else:
        splits = make_splits(ds, n_splits, n_repeats, seed, str(path))
    for tr, te in splits:
        combined = np.concatenate([tr, te])
        if len(combined) != len(ds.y) or not np.array_equal(np.sort(combined), np.arange(len(ds.y))):
            raise ValueError(f'Invalid train/test partition in {path}')
    atomic_json(identity_path, identity)
    return splits


def model_fixed(name, cfg):
    if name in GBDT_NAMES:
        return dict(n_estimators=cfg['n_estimators'], patience=cfg['patience'], n_jobs=cfg['threads'])
    if name.startswith('tabpfn'):
        return dict(max_train=cfg['tabpfn_max_train'], n_bags=cfg['n_bags'], model_version='v2')
    return dict(max_epochs=cfg['max_epochs'], patience=cfg['patience'], batch_size=cfg['batch_size'])


def model_device(name, cfg):
    return cfg.get('device_overrides', {}).get(name, cfg['device'])


def _trial_worker(name, ds, tr, va, cfg, seed, directory, trial_id):
    torch.set_num_threads(cfg['threads'])
    journal = directory / f'trial_{trial_id:03d}.json'
    if journal.exists():
        return json.loads(journal.read_text())
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed + trial_id))
    trial = study.ask()
    if name in GBDT_NAMES:
        params = suggest_gbdt(name, trial)
    else:
        params = suggest_dl('mlp' if name == 'mlp_ple' else name, trial)
        if name == 'mlp_ple':
            params.update(n_bins=trial.suggest_categorical('n_bins', [8, 16, 32]),
                          d_num_emb=trial.suggest_categorical('d_num_emb', [4, 8]))
    params.update(model_fixed(name, cfg))
    model = get_model(name, ds.task, ds.cat_cols, params, seed, model_device(name, cfg),
                      None if ds.classes is None else len(ds.classes))
    t = time.perf_counter()
    model.fit(ds.X.iloc[tr], ds.y[tr], ds.X.iloc[va], ds.y[va])
    if ds.task == 'regression':
        score = float(np.sqrt(mean_squared_error(ds.y[va], model.predict(ds.X.iloc[va]))))
    else:
        proba = model.predict_proba(ds.X.iloc[va])
        score = float(log_loss(ds.y[va], proba, labels=np.arange(len(ds.classes))))
    record = dict(params=params, score=score, seconds=time.perf_counter()-t)
    atomic_json(journal, record)
    print(f'[tune] {name} trial={trial_id+1}/{cfg["n_trials"]} loss={score:.5f}', flush=True)
    return record


def tune_model(name, ds, tr, va, cfg, seed, directory):
    """Independent Optuna random trials permit deterministic process-based scheduling."""
    if name.startswith('tabpfn'):
        return model_fixed(name, cfg), 0.0
    path = directory / 'best.json'
    if path.exists():
        saved = json.loads(path.read_text())
        return saved['params'], saved['seconds']
    directory.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get('PART_B_TUNING_WORKERS', '1'))
    if workers < 1:
        raise ValueError('PART_B_TUNING_WORKERS must be positive')
    missing = [i for i in range(cfg['n_trials']) if not (directory / f'trial_{i:03d}.json').exists()]
    start = time.perf_counter()
    if workers == 1 or not missing:
        for i in missing:
            _trial_worker(name, ds, tr, va, cfg, seed, directory, i)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(_trial_worker, name, ds, tr, va, cfg, seed, directory, i) for i in missing]
            for future in as_completed(futures):
                future.result()
    records = [json.loads((directory / f'trial_{i:03d}.json').read_text()) for i in range(cfg['n_trials'])]
    best = min(records, key=lambda r: r['score'])
    seconds = sum(r['seconds'] for r in records)
    atomic_json(path, dict(params=best['params'], score=best['score'], seconds=seconds,
                          scheduling=dict(workers=workers, remaining_trials=len(missing),
                                          remaining_wall_seconds=time.perf_counter()-start),
                          timing_note='seconds sums individual trial durations; scheduling records elapsed time for the resumed segment'))
    return best['params'], seconds


def export_csv(root):
    rows = []
    manifest = root / 'manifest.json'
    cfg = json.loads(manifest.read_text())['config'] if manifest.exists() else None
    requested_sizes = {n for n in cfg['train_sizes'] if n is not None} if cfg else set()
    for path in sorted((root / 'records').glob('*.json')):
        record = json.loads(path.read_text())
        size_label = (str(record['n_train']) if record['n_train'] in requested_sizes else 'full') if cfg else str(record['n_train'])
        for metric, value in record['metrics'].items():
            rows.append({k: record[k] for k in ['dataset', 'model', 'run_id', 'n_train',
                                                'train_time', 'infer_time']} | dict(
                metric=metric, value=value, params=json.dumps(record['params'], sort_keys=True),
                n_fit=record['n_fit'], n_val=record['n_val'], tune_time=record['tune_time'], train_size=size_label))
    if rows:
        frame = pd.DataFrame(rows)
        first = ['dataset', 'model', 'run_id', 'n_train', 'metric', 'value', 'train_time', 'infer_time', 'params']
        tmp = root / f'results.csv.{os.getpid()}.tmp'
        frame[first + ['n_fit', 'n_val', 'tune_time', 'train_size']].to_csv(tmp, index=False)
        tmp.replace(root / 'results.csv')


def environment():
    names = ['numpy', 'pandas', 'scikit-learn', 'optuna', 'torch', 'xgboost', 'lightgbm', 'catboost', 'openml', 'tabpfn']
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(platform=platform.platform(), processor=platform.processor(),
                python=platform.python_version(), libraries=versions)


def run(cfg, models=None, max_runs=None):
    if max_runs is not None and max_runs < 0:
        raise ValueError('max_runs cannot be negative')
    for key in ['n_trials', 'n_repeats', 'max_epochs', 'n_estimators', 'patience', 'threads', 'n_bags']:
        if cfg[key] < 1:
            raise ValueError(f'{key} must be positive')
    if cfg['n_splits'] < 2 or cfg['batch_size'] < 2:
        raise ValueError('n_splits and batch_size must be at least 2')
    if not 0 < cfg['val_fraction'] < 1:
        raise ValueError('val_fraction must be between 0 and 1')
    if cfg['tuning_mode'] not in ['first_split', 'per_split']:
        raise ValueError('Unknown tuning_mode')
    if not cfg['models'] or len(set(cfg['models'])) != len(cfg['models']) or not set(cfg['models']).issubset(MODEL_NAMES):
        raise ValueError('Declare distinct valid models')
    if not cfg['train_sizes'] or len(set(cfg['train_sizes'])) != len(cfg['train_sizes']):
        raise ValueError('Declare distinct train sizes')
    if any(size is not None and (isinstance(size, bool) or not isinstance(size, int)) for size in cfg['train_sizes']):
        raise ValueError('Train sizes must be integers or null')
    root = Path(cfg['out'])
    root.mkdir(parents=True, exist_ok=True)
    for folder in ['records', 'predictions', 'trials']:
        (root / folder).mkdir(exist_ok=True)
    torch.set_num_threads(cfg['threads'])
    ds = load_cached(cfg['dataset'])
    raw_fingerprint = fingerprint(ds)
    splits = shared_splits(ds, cfg['n_splits'], cfg['n_repeats'], cfg['seed'], cfg['split_dir'])
    for size in cfg['train_sizes']:
        if size is not None and not 10 <= size <= min(len(tr) for tr, _ in splits):
            raise ValueError('Train sizes must be between 10 and the smallest outer train pool')
    for name, sizes in cfg.get('train_sizes_by_model', {}).items():
        if name not in cfg['models'] or not sizes or len(set(sizes)) != len(sizes) or not set(sizes).issubset(cfg['train_sizes']):
            raise ValueError('Per-model train sizes must be a nonempty subset of train_sizes')
    if ds.name == 'house_sales':
        ds.y = HouseTarget(cfg['house_source_scale']).transform(ds.y)
    # Phần C: chọn tập đặc trưng (mặc định giữ nguyên). Đặt SAU fingerprint/split để dùng chung split.
    ds = select_features(ds, cfg.get('feature_set', 'all'), cfg.get('drop_feature_prefixes', []))
    manifest = dict(config=cfg, fingerprint=raw_fingerprint, environment=environment())
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        # Installing an optional TabPFN package cannot invalidate a GBDT/DL-only run.
        compared_old = json.loads(json.dumps(old))
        compared_new = json.loads(json.dumps(manifest))
        if not any(n.startswith('tabpfn') for n in cfg['models']):
            compared_old['environment']['libraries'].pop('tabpfn', None)
            compared_new['environment']['libraries'].pop('tabpfn', None)
        if compared_old != compared_new:
            raise ValueError('Manifest changed (configuration/data/environment). Use a new --out directory.')
    else:
        atomic_json(manifest_path, manifest)
    selected = models or cfg['models']
    if not set(selected).issubset(cfg['models']):
        raise ValueError('--models must be a subset of the manifest model list')
    limit = len(splits) if max_runs is None else min(max_runs, len(splits))
    # full-size run comes first, so subsequent learning curve runs reuse tuned parameters.
    sizes = sorted(set(cfg['train_sizes']), key=lambda n: float('inf') if n is None else n, reverse=True)
    for run_id, (outer_tr, te) in enumerate(splits[:limit]):
        full_tr, full_va = train_val_split(ds, outer_tr, cfg['val_fraction'], cfg['seed'] + run_id)
        for n in sizes:
            if n is not None and n > len(outer_tr):
                raise ValueError(f'Requested {n} rows but outer train has {len(outer_tr)}')
            if n is None or n == len(outer_tr):
                tr, va = full_tr, full_va
            else:
                # Nested subsets from disjoint fit/validation pools; n_train includes both.
                nva = max(2, int(round(n * cfg['val_fraction'])))
                tr = nested_subset(full_tr, n - nva, cfg['seed'] + run_id)
                va = nested_subset(full_va, nva, cfg['seed'] + run_id)
            n_label = len(tr) + len(va)
            for name in selected:
                if n not in cfg.get('train_sizes_by_model', {}).get(name, cfg['train_sizes']):
                    continue
                key = f'{name}__{run_id:02d}__{n_label}'
                record_path = root / 'records' / f'{key}.json'
                prediction_path = root / 'predictions' / f'{key}.npz'
                if record_path.exists() and prediction_path.exists():
                    print(f'[resume] {key}', flush=True)
                    continue
                tune_run = run_id if cfg['tuning_mode'] == 'per_split' else 0
                tuning_tr, tuning_va = (full_tr, full_va) if tune_run == run_id else train_val_split(
                    ds, splits[0][0], cfg['val_fraction'], cfg['seed'])
                params, tuning_time = tune_model(name, ds, tuning_tr, tuning_va, cfg,
                    cfg['seed'] + tune_run, root / 'trials' / f'{name}_{tune_run:02d}')
                model = get_model(name, ds.task, ds.cat_cols, params, cfg['seed'] + run_id,
                                  model_device(name, cfg), None if ds.classes is None else len(ds.classes))
                t = time.perf_counter()
                model.fit(ds.X.iloc[tr], ds.y[tr], ds.X.iloc[va], ds.y[va])
                fit_time = time.perf_counter() - t
                t = time.perf_counter()
                test_pred = model.predict(ds.X.iloc[te]) if ds.task == 'regression' else model.predict_proba(ds.X.iloc[te])
                infer_time = time.perf_counter() - t
                val_pred = model.predict(ds.X.iloc[va]) if ds.task == 'regression' else model.predict_proba(ds.X.iloc[va])
                metrics = house_metrics(ds.y[te], test_pred) if ds.name == 'house_sales' else evaluate(
                    ds.task, ds.y[te], test_pred if ds.task == 'regression' else test_pred.argmax(1),
                    None if ds.task == 'regression' else test_pred)
                tmp = prediction_path.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.savez_compressed(f, train_idx=tr, val_idx=va, test_idx=te,
                        y_val=ds.y[va], y_test=ds.y[te], val_pred=val_pred, test_pred=test_pred)
                tmp.replace(prediction_path)
                atomic_json(record_path, dict(dataset=ds.name, model=name, run_id=run_id,
                    n_train=n_label, n_fit=len(tr), n_val=len(va), n_test=len(te), params=params,
                    metrics=metrics, train_time=fit_time, infer_time=infer_time,
                    tune_time=tuning_time, actual_fit_samples=min(len(tr), params.get('max_train', len(tr))),
                    device=model_device(name, cfg),
                    best_iteration=getattr(model, 'best_iteration_', None)))
                export_csv(root)
                print(f'[run] {key} {metrics} fit={fit_time:.2f}s infer={infer_time:.2f}s', flush=True)
    export_csv(root)


def main(default_dataset=None, default_models=None, default_sizes=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path)
    p.add_argument('--dataset', choices=['credit_g', 'house_sales', 'students'], default=default_dataset or 'house_sales')
    p.add_argument('--models', nargs='+', choices=MODEL_NAMES, default=None)
    p.add_argument('--out', default=f'results/part_b/{default_dataset or "house_sales"}')
    p.add_argument('--n-trials', type=int, default=20)
    p.add_argument('--n-splits', type=int, default=5)
    p.add_argument('--n-repeats', type=int, default=2)
    p.add_argument('--max-runs', type=int)
    p.add_argument('--max-epochs', type=int, default=200)
    p.add_argument('--n-estimators', type=int, default=1000)
    p.add_argument('--patience', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--train-sizes', nargs='+', default=None, help='Integers or full; includes validation')
    p.add_argument('--tuning-mode', choices=['first_split', 'per_split'], default='first_split')
    p.add_argument('--split-dir', default='splits')
    p.add_argument('--house-source-scale', choices=['raw', 'log'], default='log')
    p.add_argument('--val-fraction', type=float, default=0.2)
    p.add_argument('--tabpfn-max-train', type=int, default=10000)
    p.add_argument('--n-bags', type=int, default=3)
    a = p.parse_args()
    if a.config:
        extra = {arg.split('=')[0] for arg in sys.argv[1:] if arg.startswith('--')} - {'--config', '--models', '--max-runs'}
        if extra:
            p.error('With --config, edit the JSON to change settings; only --models and --max-runs may override scope.')
        cfg = json.loads(a.config.read_text())
        run(cfg, models=a.models, max_runs=a.max_runs)
        return
    cfg = vars(a).copy()
    cfg.pop('config')
    cfg.pop('max_runs')
    cfg['models'] = a.models or default_models or GBDT_NAMES + ['mlp', 'resnet', 'ft_transformer', 'mlp_ple']
    cfg['train_sizes'] = [None if str(n) == 'full' else int(n) for n in (a.train_sizes or default_sizes or ['full'])]
    run(cfg, max_runs=a.max_runs)
