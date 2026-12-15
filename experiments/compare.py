"""Tổng hợp và kiểm định thống kê giữa các mô hình (phần C).

Đầu vào: một hoặc nhiều thư mục kết quả của runner (mỗi thư mục có results.csv, records/).
Quy ước:
  * Chỉ ghép cặp khi cùng (dataset, train_size, run_id, metric); mọi mô hình dùng chung split.
  * Mọi chỉ số "advantage" > 0 nghĩa là mô hình A TỐT HƠN B (đã xét chiều của metric).
  * Corrected resampled t-test (Nadeau & Bengio 2003): se = sqrt((1/n + n_test/n_train) * var(d)),
    n_test/n_train lấy từ chính các lượt ở ĐÚNG mức train_size đang so sánh.
  * Holm áp dụng cho từng họ giả thuyết (mỗi dataset x metric x train_size).
"""
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, t as student_t
from .summarize import holm, display_name

LOWER_BETTER = {'rmse', 'mae', 'mae_log', 'rmse_raw', 'mae_raw', 'log_loss'}
PRIMARY = {'credit_g': 'roc_auc', 'students': 'macro_f1', 'house_sales': 'rmse'}
GBDT = ['xgboost', 'lightgbm', 'catboost']
DL = ['mlp', 'resnet', 'ft_transformer']
CORE = GBDT + DL + ['tabpfn']
# Các cặp xác định TRƯỚC khi nhìn kết quả (câu hỏi nghiên cứu), dùng chung mọi dataset.
# Màu cố định theo mô hình (thứ tự 7 ô đầu của bảng màu đã kiểm chứng): màu đi theo thực thể, không theo thứ hạng.
MODEL_COLORS = {'xgboost': '#257de0', 'lightgbm': '#f47230', 'catboost': '#00b894', 'mlp': '#f2a600',
                'resnet': '#ee7fac', 'ft_transformer': '#6a4ce2', 'tabpfn': '#ec4647'}
NEUTRAL_COLOR = '#8a8a8a'   # biến thể/ensemble ngoài 7 mô hình chính
DEFAULT_PAIRS = [('catboost', m) for m in ['xgboost', 'lightgbm', 'mlp', 'resnet', 'ft_transformer', 'tabpfn']] + \
                [('mlp', 'resnet'), ('mlp', 'ft_transformer')]


def lower_is_better(metric):
    return metric in LOWER_BETTER


def load_results(roots):
    """Gộp results.csv của nhiều thư mục; thêm cột n_test (từ records/) và 'root'."""
    frames = []
    for root in map(Path, roots):
        df = pd.read_csv(root / 'results.csv', dtype={'train_size': 'string'})
        df['train_size'] = df['train_size'].astype(str)
        keys = {}
        for p in (root / 'records').glob('*.json'):
            r = json.loads(p.read_text())
            keys[(r['model'], int(r['run_id']), int(r['n_train']))] = r['n_test']
        df['n_test'] = [keys.get((m, int(i), int(n)), np.nan)
                        for m, i, n in zip(df.model, df.run_id, df.n_train)]
        df['root'] = str(root)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    dup = out.duplicated(['dataset', 'model', 'run_id', 'train_size', 'metric'])
    if dup.any():
        raise ValueError(f'{int(dup.sum())} dòng trùng (dataset, model, run_id, train_size, metric): '
                         'một kết quả đang được đếm hai lần giữa các thư mục.')
    return out


def metric_for(dataset, override=None):
    return (override or {}).get(dataset) or PRIMARY[dataset]


def summary_table(df, size='full'):
    """mean, sample std (ddof=1), số lượt cho mọi (dataset, model, metric) ở một mức train_size."""
    d = df[df.train_size == size]
    s = d.groupby(['dataset', 'model', 'metric']).value.agg(['mean', 'std', 'count']).reset_index()
    s['std'] = s['std'].fillna(0.0)
    s['display'] = s.model.map(display_name)
    return s


def format_mean_std(row, digits=4):
    return f"{row['mean']:.{digits}f} ± {row['std']:.{digits}f}"


def paired_test(a_vals, b_vals, ratio, lower_better):
    """a_vals, b_vals: Series cùng index run_id. Trả dict thống kê; advantage>0 = A tốt hơn."""
    paired = pd.concat([a_vals, b_vals], axis=1, keys=['a', 'b']).dropna()
    n = len(paired)
    if n < 2:
        return None
    d = (paired.b - paired.a) if lower_better else (paired.a - paired.b)   # advantage của A
    d = d.to_numpy()
    mean = float(d.mean())
    var = float(np.var(d, ddof=1))
    p_w = 1.0 if np.all(d == 0) else float(wilcoxon(d, alternative='two-sided').pvalue)
    se = float(np.sqrt((1 / n + ratio) * var))
    if se == 0:
        p_t = 1.0 if mean == 0 else 0.0
    else:
        p_t = float(2 * student_t.sf(abs(mean / se), df=n - 1))
    w = float(student_t.ppf(0.975, df=n - 1) * se)
    return dict(n_pairs=n, mean_a=float(paired.a.mean()), mean_b=float(paired.b.mean()),
                advantage_a=mean, ci_low=mean - w, ci_high=mean + w,
                win_rate_a=float((d > 0).mean() + 0.5 * (d == 0).mean()),
                wilcoxon_p=p_w, corrected_t_p=p_t,
                min_wilcoxon_p=float(2 / 2 ** n))  # p nhỏ nhất có thể đạt với n cặp


def paired_comparisons(df, dataset, metric=None, size='full', pairs=None):
    metric = metric or PRIMARY[dataset]
    d = df[(df.dataset == dataset) & (df.train_size == size) & (df.metric == metric)]
    table = d.pivot(index='run_id', columns='model', values='value')
    ratio_tab = d.assign(r=d.n_test / d.n_train).pivot(index='run_id', columns='model', values='r')
    rows = []
    for a, b in (pairs if pairs is not None else DEFAULT_PAIRS):
        if a not in table or b not in table:
            continue
        idx = table[[a, b]].dropna().index
        if len(idx) < 2:
            continue
        r = ratio_tab.loc[idx, a].mean()
        if not np.isfinite(r):
            raise ValueError('Thiếu n_test trong records/ nên không tính được corrected t-test')
        res = paired_test(table[a], table[b], float(r), lower_is_better(metric))
        rows.append(dict(dataset=dataset, metric=metric, train_size=size, model_a=a, model_b=b,
                         ratio_ntest_ntrain=float(r), **res))
    out = pd.DataFrame(rows)
    if len(out):
        out['wilcoxon_p_holm'] = holm(out.wilcoxon_p)
        out['corrected_t_p_holm'] = holm(out.corrected_t_p)
        out['family_size'] = len(out)
    return out


def average_ranks(df, size='full', models=None, metric_override=None):
    """Hạng trung bình của mô hình qua các dataset (hạng 1 = tốt nhất). Chỉ để mô tả."""
    models = models or CORE
    cols = {}
    for ds in sorted(df.dataset.unique()):
        m = metric_for(ds, metric_override)
        d = df[(df.dataset == ds) & (df.train_size == size) & (df.metric == m) & df.model.isin(models)]
        if d.empty:
            continue
        mean = d.groupby('model').value.mean()
        cols[ds] = mean.rank(ascending=lower_is_better(m), method='average')
    ranks = pd.DataFrame(cols)
    ranks = ranks.dropna(how='any')          # chỉ giữ mô hình có mặt ở mọi dataset
    ranks['average_rank'] = ranks.mean(axis=1)
    return ranks.sort_values('average_rank')


def gap_by_size(df, dataset, metric=None, dl=DL, gbdt=GBDT):
    """So sánh DL tốt nhất với GBDT tốt nhất theo từng mức dữ liệu (chỉ mô tả; chọn 'tốt nhất'
    bằng mean của chính mức đó nên hơi lạc quan cho cả hai phía như nhau)."""
    metric = metric or PRIMARY[dataset]
    lower = lower_is_better(metric)
    rows = []
    d = df[(df.dataset == dataset) & (df.metric == metric)]
    for size, g in d.groupby('train_size'):
        means = g.groupby('model').value.mean()
        pick = lambda names: (means[[m for m in names if m in means.index]].idxmin() if lower
                              else means[[m for m in names if m in means.index]].idxmax()) \
            if any(m in means.index for m in names) else None
        bd, bg = pick(dl), pick(gbdt)
        if bd is None or bg is None:
            continue
        adv = (means[bg] - means[bd]) if lower else (means[bd] - means[bg])   # >0: DL tốt hơn
        row = dict(dataset=dataset, metric=metric, train_size=size,
                   n_train=float(g.n_train.mean()), best_dl=bd, best_gbdt=bg,
                   dl_mean=float(means[bd]), gbdt_mean=float(means[bg]),
                   dl_advantage=float(adv), dl_advantage_pct=float(100 * adv / abs(means[bg])))
        if 'tabpfn' in means.index:
            tab = (means[bg] - means['tabpfn']) if lower else (means['tabpfn'] - means[bg])
            row['tabpfn_advantage'] = float(tab)
            row['tabpfn_advantage_pct'] = float(100 * tab / abs(means[bg]))
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out['_o'] = out.train_size.map(lambda s: np.inf if s == 'full' else float(s))
        out = out.sort_values('_o').drop(columns='_o').reset_index(drop=True)
    return out


def variants_table(variant_roots, models=None, metric=None, size='full'):
    """So sánh cùng mô hình trên các biến thể đặc trưng (all/numeric/categorical/no_sem...).
    Trả (bảng mean±std, bảng kiểm định từng biến thể so với 'all' theo run_id)."""
    parts = []
    for name, root in variant_roots.items():
        d = load_results([root])          # từng thư mục riêng: các biến thể cố ý trùng (model, run_id)
        d['variant'] = name
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    dataset = df.dataset.iloc[0]
    metric = metric or PRIMARY[dataset]
    d = df[(df.metric == metric) & (df.train_size == size)]
    if models:
        d = d[d.model.isin(models)]
    summ = d.groupby(['model', 'variant']).value.agg(['mean', 'std', 'count']).reset_index()
    tests = []
    base = 'all' if 'all' in variant_roots else next(iter(variant_roots))
    for model, g in d.groupby('model'):
        piv = g.pivot(index='run_id', columns='variant', values='value')
        for v in piv.columns:
            if v == base or base not in piv:
                continue
            res = paired_test(piv[base], piv[v], ratio=0.25, lower_better=lower_is_better(metric))
            if res:
                # advantage_a = base tốt hơn biến thể bao nhiêu (= mức giảm khi bỏ đặc trưng)
                tests.append(dict(model=model, variant=v, baseline=base, metric=metric,
                                  drop_vs_baseline=res['advantage_a'], n_pairs=res['n_pairs'],
                                  wilcoxon_p=res['wilcoxon_p'], win_rate_baseline=res['win_rate_a']))
    tests = pd.DataFrame(tests)
    if len(tests):
        tests['wilcoxon_p_holm'] = holm(tests.wilcoxon_p)
    return summ, tests


def to_markdown(frame, floatfmt='{:.4f}'):
    """Bảng markdown không cần thư viện tabulate."""
    if frame.empty:
        return '(trống)'
    cols = list(frame.columns)
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return 'nan' if not np.isfinite(v) else (f'{v:.2e}' if 0 < abs(v) < 1e-3 else floatfmt.format(v))
        return str(v)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join('---' for _ in cols) + '|']
    lines += ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in frame.itertuples(index=False)]
    return '\n'.join(lines)
