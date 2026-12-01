"""Check train-only transforms, model contracts, target scale and experiment integrity."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pytest
from tabgbdt.preprocess import TreePreprocessor
from tabgbdt.models import get_model
from experiments.house_data import HouseTarget, house_metrics
from experiments.numerical_embeddings import PiecewiseLinearEmbedding, NumericalMLPModel
from experiments.runner import nested_subset, shared_splits, export_csv
from tabdl.data import Dataset
import torch


def sample(task):
    rng = np.random.RandomState(42)
    X = pd.DataFrame({'x': rng.randn(120), 'cat': rng.choice(['a', 'b'], 120)})
    y = X.x.to_numpy() + (X.cat == 'a').to_numpy() * 0.4
    if task == 'binary':
        y = (y > np.median(y)).astype(int)
    elif task == 'multiclass':
        y = np.digitize(y, np.quantile(y, [1/3, 2/3]))
    return X, y


@pytest.mark.parametrize('native', [False, True])
def test_encoder_uses_only_train(native):
    train = pd.DataFrame({'x': [1., 3., np.nan], 'cat': ['a', 'b', None]})
    val = pd.DataFrame({'x': [np.nan, 1e9], 'cat': ['unseen', None]})
    prep = TreePreprocessor(['cat'], native).fit(train)
    out = prep.transform(val)
    assert prep.medians_['x'] == 2
    if native:
        assert out.x.iloc[0] == 2
        assert out['cat'].iloc[0] == 'unseen'
    else:
        assert out[0, 0] == 2
        assert out[0, 1:].sum() == 0


@pytest.mark.parametrize('name', ['xgboost', 'lightgbm', 'catboost'])
@pytest.mark.parametrize('task', ['binary', 'multiclass', 'regression'])
def test_gbdt_contract(name, task):
    X, y = sample(task)
    m = get_model(name, task, ['cat'], {'n_estimators': 12, 'patience': 3, 'n_jobs': 2})
    m.fit(X.iloc[:80], y[:80], X.iloc[80:100], y[80:100])
    test = X.iloc[100:].copy()
    test['cat'] = 'unseen'
    pred = m.predict(test)
    assert pred.shape == (20,) and np.isfinite(pred).all()
    assert 0 < m.best_iteration_ <= 12
    if task != 'regression':
        proba = m.predict_proba(test)
        assert proba.shape == (20, len(np.unique(y)))
        np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)


def test_house_scale_and_metrics():
    raw = np.array([1e5, 2e5, 5e5])
    log = HouseTarget('raw').transform(raw)
    np.testing.assert_allclose(HouseTarget('log').transform(log), log)
    np.testing.assert_allclose(HouseTarget.inverse(log), raw)
    metrics = house_metrics(log, log)
    assert metrics['rmse'] == metrics['rmse_raw'] == 0
    assert metrics['r2_raw'] == 1
    with pytest.raises(ValueError):
        HouseTarget('raw').transform([0])


def test_ple_gradients_and_fit():
    emb = PiecewiseLinearEmbedding([[0, 1, 2], [1, 1, 1]], 4)
    output = emb(torch.tensor([[0.5, 1.], [9., -1.]]))
    assert output.shape == (2, 8) and torch.isfinite(output).all()
    output.sum().backward()
    assert torch.isfinite(emb.weight.grad).all()
    X, y = sample('regression')
    model = NumericalMLPModel('regression', ['cat'], {'max_epochs': 2, 'n_bins': 4})
    model.fit(X.iloc[:80], y[:80], X.iloc[80:100], y[80:100])
    assert np.isfinite(model.predict(X.iloc[100:])).all()


def test_nested_subsets_and_split_validation(tmp_path):
    a = nested_subset(np.arange(100), 20, 0)
    b = nested_subset(np.arange(100), 50, 0)
    np.testing.assert_array_equal(a, b[:20])
    X, y = sample('regression')
    ds = Dataset('test', X, y, ['cat'], 'regression')
    splits = shared_splits(ds, 3, 2, 0, tmp_path)
    assert len(splits) == 6
    for tr, te in splits:
        assert not set(tr) & set(te)
    with pytest.raises(ValueError, match='metadata differs'):
        shared_splits(ds, 3, 2, 9, tmp_path)


def test_export_is_idempotent(tmp_path):
    (tmp_path / 'records').mkdir()
    record = dict(dataset='test', model='xgboost', run_id=0, n_train=80, n_fit=64,
        n_val=16, train_time=1, infer_time=0.1, tune_time=2, params={}, metrics={'rmse': 1.})
    (tmp_path / 'records' / 'one.json').write_text(json.dumps(record))
    export_csv(tmp_path)
    export_csv(tmp_path)
    assert len(pd.read_csv(tmp_path / 'results.csv')) == 1


def test_ensemble_validation_weights():
    from experiments.ensemble import convex_weights
    y = np.array([1., 2., 3., 4.])
    weights = convex_weights(y, [y, y + 10])
    assert weights[0] > .999
    assert weights.min() >= 0
    np.testing.assert_allclose(weights.sum(), 1)


def test_holm_correction():
    from experiments.summarize import holm
    np.testing.assert_allclose(holm([.04, .001, .03]), [.06, .003, .06])


def test_runner_resume_and_manifest(tmp_path, monkeypatch):
    import experiments.runner as runner
    X, y = sample('binary')
    ds = Dataset('synthetic', X, y, ['cat'], 'binary', ['0', '1'])
    monkeypatch.setattr(runner, 'load_cached', lambda name: ds)
    cfg = dict(dataset='synthetic', out=str(tmp_path / 'results'), n_splits=3, n_repeats=1,
        seed=0, split_dir=str(tmp_path / 'splits'), threads=2, device='cpu', val_fraction=.2,
        models=['catboost'], train_sizes=[None], tuning_mode='per_split', n_trials=1,
        n_estimators=12, patience=3, max_epochs=2, batch_size=32, tabpfn_max_train=100, n_bags=2,
        house_source_scale='log')
    runner.run(cfg, max_runs=1)
    path = tmp_path / 'results' / 'results.csv'
    before = path.read_bytes()
    def unexpected_fit(*args, **kwargs):
        raise AssertionError('Completed runs must not fit again')
    monkeypatch.setattr(runner, 'get_model', unexpected_fit)
    runner.run(cfg, max_runs=1)
    assert path.read_bytes() == before
    prediction = next((tmp_path / 'results' / 'predictions').glob('*.npz'))
    with np.load(prediction) as f:
        assert not set(f['train_idx']) & set(f['val_idx'])
        assert not set(f['train_idx']) & set(f['test_idx'])
        assert not set(f['val_idx']) & set(f['test_idx'])
    cfg['n_trials'] = 2
    with pytest.raises(ValueError, match='Manifest changed'):
        runner.run(cfg, max_runs=1)


def test_parallel_tuning_matches_serial(tmp_path, monkeypatch):
    from experiments.runner import tune_model
    X, y = sample('regression')
    ds = Dataset('test', X, y, ['cat'], 'regression')
    cfg = dict(n_trials=2, n_estimators=12, patience=3, threads=2, device='cpu')
    tr, va = np.arange(80), np.arange(80, 100)
    monkeypatch.setenv('PART_B_TUNING_WORKERS', '1')
    serial, _ = tune_model('catboost', ds, tr, va, cfg, 0, tmp_path / 'serial')
    monkeypatch.setenv('PART_B_TUNING_WORKERS', '2')
    parallel, _ = tune_model('catboost', ds, tr, va, cfg, 0, tmp_path / 'parallel')
    assert serial == parallel
    for i in range(2):
        a = json.loads((tmp_path / 'serial' / f'trial_{i:03d}.json').read_text())
        b = json.loads((tmp_path / 'parallel' / f'trial_{i:03d}.json').read_text())
        np.testing.assert_allclose(a['score'], b['score'], rtol=1e-10)


def test_import_requires_compatible_protocol_and_device(tmp_path, monkeypatch):
    import experiments.runner as runner
    from scripts.import_b_runs import import_runs
    from scripts.review_b import review
    X, y = sample('binary')
    ds = Dataset('synthetic', X, y, ['cat'], 'binary', ['0', '1'])
    monkeypatch.setattr(runner, 'load_cached', lambda name: ds)
    cfg = dict(dataset='synthetic', out=str(tmp_path/'source'), n_splits=3, n_repeats=1,
        seed=0, split_dir=str(tmp_path/'splits'), threads=2, device='cpu', val_fraction=.2,
        models=['catboost'], train_sizes=[None], tuning_mode='first_split', n_trials=1,
        n_estimators=12, patience=3, max_epochs=2, batch_size=32, tabpfn_max_train=100,
        n_bags=2, house_source_scale='log')
    runner.run(cfg, max_runs=1)
    destination_cfg = dict(cfg, out=str(tmp_path/'destination'))
    config_path = tmp_path/'config.json'
    config_path.write_text(json.dumps(destination_cfg))
    import_runs(tmp_path/'source', config_path, ['catboost'])
    result = review(tmp_path/'destination')
    assert result['valid'] and not result['complete']
    import_runs(tmp_path/'source', config_path, ['catboost'], skip_existing=True)
    assert len(list((tmp_path/'destination'/'records').glob('*.json'))) == 1
    prediction = next((tmp_path/'destination'/'predictions').glob('*.npz'))
    prediction.unlink()
    import_runs(tmp_path/'source', config_path, ['catboost'], skip_existing=True)
    assert prediction.exists()
    destination_cfg.update(out=str(tmp_path/'wrong_device'), device='cuda')
    config_path.write_text(json.dumps(destination_cfg))
    with pytest.raises(ValueError, match='device differs'):
        import_runs(tmp_path/'source', config_path, ['catboost'])


def test_research_contrasts_have_separate_holm_family(tmp_path):
    from experiments.summarize import comparisons
    (tmp_path/'records').mkdir()
    (tmp_path/'manifest.json').write_text(json.dumps({'config': {'dataset': 'house_sales'}}))
    rows = []
    for i in range(10):
        (tmp_path/'records'/f'{i}.json').write_text(json.dumps(
            dict(run_id=i, n_test=20, n_fit=64, n_val=16)))
        for model, base in [('mlp', 1.), ('ft_transformer', .8), ('lightgbm', .7)]:
            rows.append(dict(run_id=i, model=model, metric='rmse', train_size='full', value=base+i*.01))
    frame = pd.DataFrame(rows)
    selected = comparisons(frame, 'rmse', tmp_path)
    diagnostic = comparisons(frame, 'rmse', tmp_path, planned_only=False)
    assert len(selected) == 1 and len(diagnostic) == 3
    assert {selected.iloc[0].model_a, selected.iloc[0].model_b} == {'mlp', 'ft_transformer'}


def test_ensemble_rebuilds_missing_prediction_artifacts(tmp_path):
    from experiments.ensemble import run
    (tmp_path/'records').mkdir()
    (tmp_path/'predictions').mkdir()
    (tmp_path/'manifest.json').write_text(json.dumps({'config': {
        'dataset': 'house_sales', 'train_sizes': [None]}}))
    y_val, y_test = np.array([12., 13., 14.]), np.array([12.5, 13.5, 14.5])
    for name, bias in [('catboost', .1), ('ft_transformer', .2)]:
        record = dict(dataset='house_sales', model=name, run_id=0, n_train=6,
            n_fit=3, n_val=3, n_test=3, params={}, train_time=1., infer_time=.1,
            tune_time=2., metrics=house_metrics(y_test, y_test+bias))
        (tmp_path/'records'/f'{name}__00__6.json').write_text(json.dumps(record))
        np.savez(tmp_path/'predictions'/f'{name}__00__6.npz', train_idx=[0,1,2],
            val_idx=[3,4,5], test_idx=[6,7,8], y_val=y_val, y_test=y_test,
            val_pred=y_val+bias, test_pred=y_test+bias)
    members = ['catboost', 'ft_transformer']
    run(tmp_path, members)
    prediction = next((tmp_path/'predictions').glob('ensemble_weighted*.npz'))
    prediction.unlink()
    run(tmp_path, members)
    assert prediction.exists()
    assert len(list((tmp_path/'records').glob('*.json'))) == 4
    frame = pd.read_csv(tmp_path/'results.csv')
    assert not frame.duplicated(['model','run_id','n_train','metric']).any()
