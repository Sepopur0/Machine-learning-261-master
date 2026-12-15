"""Kiểm tra phần C: chọn đặc trưng, runner với biến thể đặc trưng, module thống kê."""
import json
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np
import pandas as pd
import pytest
from scipy.stats import wilcoxon
from tabdl.data import Dataset
from experiments.feature_subsets import select_features
from experiments import compare as C


def synthetic(n=240):
    rng = np.random.RandomState(0)
    X = pd.DataFrame({f'num_{i}': rng.randn(n) for i in range(4)})
    X['Curricular units 1st sem (a)'] = rng.randn(n)
    X['Curricular_units_2nd_sem_b'] = rng.randn(n)
    for j in range(3):
        X[f'cat_{j}'] = rng.choice(['a', 'b', 'c'], n)
    y = (X.num_0 + 0.5 * (X.cat_0 == 'a') + 0.3 * rng.randn(n) > 0).astype(int) + (X.num_1 > 1).astype(int)
    return Dataset('students', X, y.to_numpy(), ['cat_0', 'cat_1', 'cat_2'], 'multiclass', ['0', '1', '2'])


def test_select_features_variants():
    ds = synthetic()
    assert select_features(ds) is ds
    num = select_features(ds, 'numeric')
    assert num.cat_cols == [] and all(c not in ds.cat_cols for c in num.X.columns)
    cat = select_features(ds, 'categorical')
    assert list(cat.X.columns) == ds.cat_cols and cat.cat_cols == ds.cat_cols
    d2 = select_features(ds, drop_prefixes=['curricular_units_2nd_sem'])      # không phân biệt hoa thường
    assert 'Curricular_units_2nd_sem_b' not in d2.X.columns and 'Curricular units 1st sem (a)' in d2.X.columns
    d12 = select_features(ds, drop_prefixes=['Curricular_units_1st_sem', 'Curricular_units_2nd_sem'])   # khoảng trắng = '_'
    assert d12.X.shape[1] == ds.X.shape[1] - 2
    assert ds.X.shape[1] == 9                          # dữ liệu gốc không bị sửa
    with pytest.raises(ValueError):
        select_features(ds, drop_prefixes=['không_tồn_tại'])
    with pytest.raises(ValueError):
        select_features(ds, 'bogus')
    only_cat = Dataset('x', ds.X[ds.cat_cols], ds.y, ds.cat_cols, 'multiclass', ds.classes)
    with pytest.raises(ValueError):
        select_features(only_cat, 'numeric')


def write_cache(root, ds):
    d = Path(root) / 'data_cache' / 'part_b' / ds.name
    d.mkdir(parents=True)
    ds.X.to_parquet(d / 'features.parquet', index=False)
    np.save(d / 'target.npy', ds.y)
    (d / 'metadata.json').write_text(json.dumps(dict(cat_cols=ds.cat_cols, task=ds.task, classes=ds.classes)))


def cfg(name, **extra):
    c = dict(dataset='students', models=['catboost', 'mlp'], out=f'results/{name}', n_trials=2, n_splits=3,
             n_repeats=2, max_epochs=3, n_estimators=30, patience=3, batch_size=64, threads=1, seed=0,
             device='cpu', train_sizes=[None], tuning_mode='first_split', split_dir='splits',
             house_source_scale='log', val_fraction=0.2, tabpfn_max_train=100, n_bags=1)
    c.update(extra)
    return c


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    import os
    from experiments.runner import run
    root = tmp_path_factory.mktemp('repo_c')
    old = os.getcwd()
    os.chdir(root)
    try:
        write_cache(root, synthetic())
        variants = {'all': {}, 'numeric': dict(feature_set='numeric'), 'categorical': dict(feature_set='categorical'),
                    'no_sem2': dict(drop_feature_prefixes=['Curricular_units_2nd_sem'])}
        for k, v in variants.items():
            run(cfg(k, **v))
        yield root, variants
    finally:
        os.chdir(old)


def test_runner_variants_share_splits_and_use_subsets(runs):
    root, variants = runs
    first = None
    for k in variants:
        df = pd.read_csv(root / 'results' / k / 'results.csv')
        assert df.groupby('model').run_id.nunique().eq(6).all()
        pred = np.load(root / 'results' / k / 'predictions' / 'catboost__00__160.npz')
        first = pred['test_idx'] if first is None else first
        assert (pred['test_idx'] == first).all()                   # cùng split cho mọi biến thể
    # manifest ghi lại feature_set để biết lần chạy dùng tập nào
    m = json.loads((root / 'results' / 'numeric' / 'manifest.json').read_text())
    assert m['config']['feature_set'] == 'numeric'
    # cùng seed/dữ liệu: biến thể all không đổi so với chạy không có khoá feature_set
    assert 'feature_set' not in json.loads((root / 'results' / 'all' / 'manifest.json').read_text())['config']


def test_compare_on_runner_output(runs):
    root, variants = runs
    df = C.load_results([root / 'results' / 'all'])
    assert {'n_test'} <= set(df.columns) and df.n_test.notna().all()
    pc = C.paired_comparisons(df, 'students', 'macro_f1', 'full', pairs=[('catboost', 'mlp')])
    assert len(pc) == 1 and pc.n_pairs.iloc[0] == 6
    assert abs(pc.ratio_ntest_ntrain.iloc[0] - 0.5) < 0.01          # 3-fold: n_test/n_train = 0.5
    summ, tests = C.variants_table({k: root / 'results' / k for k in variants}, metric='macro_f1')
    assert set(summ.variant) == set(variants) and set(tests.variant) == {'numeric', 'categorical', 'no_sem2'}
    with pytest.raises(ValueError):                                 # cùng kết quả đếm 2 lần phải bị chặn
        C.load_results([root / 'results' / 'all', root / 'results' / 'all'])


def test_direction_and_math():
    a = pd.Series([0.1, 0.2, 0.15, 0.12, 0.18, 0.11])
    b = a + np.array([0.01, 0.03, 0.02, 0.015, 0.02, 0.01])
    low = C.paired_test(a, b, 0.25, lower_better=True)               # a có sai số nhỏ hơn -> A tốt hơn
    high = C.paired_test(a, b, 0.25, lower_better=False)
    assert low['advantage_a'] > 0 > high['advantage_a']
    assert low['wilcoxon_p'] == pytest.approx(wilcoxon(b - a).pvalue)
    assert low['min_wilcoxon_p'] == pytest.approx(2 / 64)
    d = (b - a).to_numpy()
    se = np.sqrt((1 / 6 + 0.25) * d.var(ddof=1))
    assert low['ci_high'] - low['ci_low'] == pytest.approx(2 * 2.5706 * se, rel=1e-3)


def test_corrected_t_ratio_is_independent_of_record_order():
    """Hồi quy: tỉ lệ n_test/n_train phải lấy đúng ở mức đang so sánh, không phụ thuộc thứ tự bản ghi."""
    rng = np.random.RandomState(1)
    rows = []
    for size, ratio_n in [('1000', 4.0), ('full', 0.25)]:
        for m, shift in [('a', 0.0), ('b', 0.01)]:
            for r in range(10):
                rows.append(dict(dataset='d', model=m, run_id=r, train_size=size, metric='rmse',
                                 value=0.2 + shift + 0.002 * rng.randn(), n_train=1000 if size == '1000' else 800,
                                 n_test=4000 if size == '1000' else 200))
    df = pd.DataFrame(rows)
    p1 = C.paired_comparisons(df, 'd', 'rmse', 'full', pairs=[('a', 'b')])
    p2 = C.paired_comparisons(df.sample(frac=1, random_state=3), 'd', 'rmse', 'full', pairs=[('a', 'b')])
    assert p1.ratio_ntest_ntrain.iloc[0] == pytest.approx(0.25)
    assert p1.corrected_t_p.iloc[0] == pytest.approx(p2.corrected_t_p.iloc[0])


B_ROOT = REPO / 'results' / 'part_b' / 'house_final'


@pytest.mark.skipif(not (B_ROOT / 'results.csv').exists(), reason='Không có kết quả House của B')
def test_wilcoxon_matches_part_b_house(tmp_path):
    import subprocess, sys
    # Tạo lại báo cáo B từ chính kết quả hiện tại (báo cáo đã commit có thể là của lần chạy cũ).
    subprocess.run([sys.executable, str(REPO / 'scripts/summarize_b.py'), '--root', str(B_ROOT),
                    '--out', str(tmp_path)], check=True, capture_output=True)
    df = C.load_results([B_ROOT])
    mine = C.paired_comparisons(df, 'house_sales', 'rmse', 'full',
                                pairs=[('catboost', 'tabpfn'), ('catboost', 'lightgbm'), ('mlp', 'ft_transformer')])
    b = pd.read_csv(tmp_path / 'all_pairs_exploratory.csv')
    for _, r in mine.iterrows():
        m = b[((b.model_a == r.model_a) & (b.model_b == r.model_b)) | ((b.model_a == r.model_b) & (b.model_b == r.model_a))].iloc[0]
        assert r.wilcoxon_p == pytest.approx(m.wilcoxon_p, rel=1e-9)
        assert r.ratio_ntest_ntrain == pytest.approx(0.25, abs=1e-3)
