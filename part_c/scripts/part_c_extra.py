"""Phân tích bổ sung cho phần C, dùng lại hàm trong experiments/compare.py (không sửa code có sẵn).

  python scripts/part_c_extra.py \
      --roots results/all/credit_g_gbdt results/all/credit_g_dl results/all/house_sales results/all/students_main \
      --variant all=results/all/students_main numeric_only=results/all/students_numeric_only \
                categorical_only=results/all/students_categorical_only no_sem2=results/all/students_no_sem2 \
                no_sem=results/all/students_no_sem \
      --out report/part_c/extra

Ba việc (mỗi việc lấp một khoảng trống của compare.py hiện tại):
 1. best_vs_best.csv: DEFAULT_PAIRS chỉ so với CatBoost, trong khi CatBoost không phải GBDT tốt nhất trên credit_g/students.
    Ở đây so DL tốt nhất với GBDT tốt nhất, TabPFN với GBDT tốt nhất, TabPFN với DL tốt nhất. "Tốt nhất" chọn theo mean
    trên chính dữ liệu đó nên đây là phân tích POST-HOC (hơi lạc quan cho mô hình được chọn); phải ghi rõ trong báo cáo.
 2. gap_by_size_common.csv: gap_by_size của compare.py dùng tập mô hình khác nhau ở các mức dữ liệu (XGBoost và ResNet chỉ
    có ở 'full'), nên xu hướng theo kích thước bị lẫn. Ở đây chỉ dùng các mô hình có mặt ở MỌI mức.
 3. variant_gaps.csv (RQ3): compare.variants_table so từng mô hình giữa các biến thể, nhưng RQ3 hỏi khoảng cách DL - GBDT có
    đổi theo loại đặc trưng không. Ở đây tính hiệu số (mô hình - CatBoost) trong từng biến thể rồi kiểm định hiệu số-của-hiệu-số.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from experiments import compare as C
from experiments.summarize import holm


def best_of(means, names, lower):
    c = [m for m in names if m in means.index]
    return None if not c else (means[c].idxmin() if lower else means[c].idxmax())


def best_vs_best(df, size='full'):
    out = []
    for ds in sorted(df.dataset.unique()):
        metric = C.PRIMARY[ds]
        lower = C.lower_is_better(metric)
        d = df[(df.dataset == ds) & (df.train_size == size) & (df.metric == metric)]
        means = d.groupby('model').value.mean()
        bd, bg = best_of(means, C.DL, lower), best_of(means, C.GBDT, lower)
        pairs = [(bd, bg)]
        if 'tabpfn' in means.index:
            pairs += [('tabpfn', bg), ('tabpfn', bd)]
        pairs = [p for p in pairs if None not in p and p[0] != p[1]]
        t = C.paired_comparisons(df, ds, metric, size, pairs=pairs)
        if len(t):
            t['selection'] = 'post-hoc: mô hình tốt nhất chọn theo mean trên chính dữ liệu này'
            out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def common_gap(df, dataset):
    """gap DL-GBDT theo mức dữ liệu, chỉ dùng mô hình có ở mọi mức."""
    metric = C.PRIMARY[dataset]
    d = df[(df.dataset == dataset) & (df.metric == metric)]
    have = d.groupby('model').train_size.nunique()
    common = set(have[have == d.train_size.nunique()].index)
    return C.gap_by_size(df, dataset, metric, dl=[m for m in C.DL if m in common],
                         gbdt=[m for m in C.GBDT if m in common]), sorted(common)


def variant_gaps(variant_roots, models=('tabpfn', 'ft_transformer', 'mlp'), ref='catboost'):
    frames = {}
    for name, root in variant_roots.items():
        d = C.load_results([root])
        frames[name] = d
    ds = next(iter(frames.values())).dataset.iloc[0]
    metric = C.PRIMARY[ds]
    lower = C.lower_is_better(metric)
    ratio = float(frames['all'].assign(r=lambda x: x.n_test / x.n_train).r.mean())
    rows, adv = [], {}
    for name, d in frames.items():
        d = d[(d.train_size == 'full') & (d.metric == metric)]
        piv = d.pivot(index='run_id', columns='model', values='value')
        for m in models:
            if m in piv and ref in piv:
                a = (piv[ref] - piv[m]) if lower else (piv[m] - piv[ref])      # >0: m tốt hơn CatBoost
                adv[(name, m)] = a
                t = C.paired_test(piv[m], piv[ref], ratio, lower)
                rows.append(dict(variant=name, model=m, vs=ref, n_pairs=t['n_pairs'], mean_model=t['mean_a'],
                                 mean_ref=t['mean_b'], advantage=t['advantage_a'], ci_low=t['ci_low'],
                                 ci_high=t['ci_high'], wilcoxon_p=t['wilcoxon_p'], corrected_t_p=t['corrected_t_p']))
    gaps = pd.DataFrame(rows)
    # Holm trong từng biến thể (họ = các mô hình so với CatBoost)
    gaps['wilcoxon_p_holm'] = gaps.groupby('variant').wilcoxon_p.transform(holm)
    gaps['corrected_t_p_holm'] = gaps.groupby('variant').corrected_t_p.transform(holm)
    # hiệu số-của-hiệu số: gap ở biến thể v so với gap ở 'all'
    inter = []
    for (name, m), a in adv.items():
        if name == 'all':
            continue
        t = C.paired_test(adv[('all', m)], a, ratio, lower_better=False)
        inter.append(dict(variant=name, model=m, vs=ref, gap_all=float(adv[('all', m)].mean()), gap_variant=float(a.mean()),
                          gap_change=t['advantage_a'], ci_low=t['ci_low'], ci_high=t['ci_high'],
                          wilcoxon_p=t['wilcoxon_p'], corrected_t_p=t['corrected_t_p']))
    inter = pd.DataFrame(inter)
    inter['wilcoxon_p_holm'] = holm(inter.wilcoxon_p)
    inter['corrected_t_p_holm'] = holm(inter.corrected_t_p)
    return gaps, inter


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ['# Phân tích bổ sung phần C', '']
    df = C.load_results(a.roots)
    bb = best_vs_best(df)
    bb.to_csv(out / 'best_vs_best.csv', index=False)
    cols = ['dataset', 'metric', 'model_a', 'model_b', 'advantage_a', 'ci_low', 'ci_high', 'wilcoxon_p', 'wilcoxon_p_holm',
            'corrected_t_p', 'corrected_t_p_holm']
    md += ['## 1. Mô hình tốt nhất theo nhóm (post-hoc), full', '', C.to_markdown(bb[cols]), '']
    for ds in sorted(df.dataset.unique()):
        g, common = common_gap(df, ds)
        if len(g) > 1:
            g.to_csv(out / f'gap_by_size_common_{ds}.csv', index=False)
            md += [f'## 2. Gap DL - GBDT theo kích thước, {ds} (chỉ mô hình có ở mọi mức: {", ".join(common)})', '',
                   C.to_markdown(g), '']
    if a.variant:
        roots = {kv.split('=')[0]: kv.split('=', 1)[1] for kv in a.variant}
        gaps, inter = variant_gaps(roots)
        gaps.to_csv(out / 'variant_gaps.csv', index=False)
        inter.to_csv(out / 'variant_gap_change.csv', index=False)
        md += ['## 3. RQ3: mô hình so với CatBoost trong từng biến thể đặc trưng (advantage > 0: mô hình tốt hơn CatBoost)', '',
               C.to_markdown(gaps), '',
               'Gap có đổi so với biến thể "all" không (gap_change > 0: lợi thế so với CatBoost tăng khi bỏ đặc trưng):', '',
               C.to_markdown(inter), '']
    (out / 'extra_tables.md').write_text('\n'.join(md), encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--roots', nargs='+', required=True)
    p.add_argument('--variant', nargs='+')
    p.add_argument('--out', required=True)
    main(p.parse_args())
