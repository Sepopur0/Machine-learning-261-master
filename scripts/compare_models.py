"""Tổng hợp + kiểm định thống kê cho báo cáo (phần C).

Chế độ chính (gộp kết quả của A và B, mọi dataset):
  python scripts/compare_models.py main \
      --roots results/part_b/credit_g results/part_a/credit_g results/part_b/house_final \
              results/part_c/students_main \
      --out report/part_c/main

Chế độ biến thể đặc trưng (S2/S4):
  python scripts/compare_models.py variants --dataset students \
      --variant all=results/part_c/students_main numeric=results/part_c/students_numeric_only \
      --out report/part_c/variants_students
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from experiments import compare as C
from experiments.summarize import display_name


def save(frame, out, name):
    frame.to_csv(out / f'{name}.csv', index=False)
    return C.to_markdown(frame)


def plot_full(summary, dataset, metric, out):
    d = summary[(summary.dataset == dataset) & (summary.metric == metric)].copy()
    d = d.sort_values('mean', ascending=C.lower_is_better(metric))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(d) + 1.2))
    ax.barh(d.display, d['mean'], xerr=d['std'], capsize=3,
            color=[C.MODEL_COLORS.get(m, C.NEUTRAL_COLOR) for m in d.model])
    for y, (m, s) in enumerate(zip(d['mean'], d['std'])):
        ax.text(m + s + 0.001, y, f'{m:.4f}', va='center', fontsize=8)
    ax.invert_yaxis()
    lo, hi = (d['mean'] - d['std']).min(), (d['mean'] + d['std']).max()
    pad = (hi - lo) * 0.35 or 0.01
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel(f'{metric} (mean ± std)' + ('  — thấp hơn là tốt hơn' if C.lower_is_better(metric) else '  — cao hơn là tốt hơn'))
    ax.set_title(dataset)
    fig.tight_layout()
    fig.savefig(out / f'full_{dataset}.png', dpi=200)
    plt.close(fig)


def plot_curve(df, dataset, metric, out):
    d = df[(df.dataset == dataset) & (df.metric == metric)]
    if d.train_size.nunique() < 2:
        return False
    g = d.groupby(['model', 'train_size']).agg(mean=('value', 'mean'), std=('value', 'std'),
                                                n=('n_train', 'mean')).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model, h in g.groupby('model'):
        h = h.sort_values('n')
        ax.errorbar(h.n, h['mean'], yerr=h['std'].fillna(0), marker='o', capsize=2, label=display_name(model),
                    color=C.MODEL_COLORS.get(model, C.NEUTRAL_COLOR), linestyle='-' if model in C.MODEL_COLORS else ':')
    ax.set_xscale('log')
    ax.set_xlabel('Số mẫu train (gồm validation)')
    ax.set_ylabel(metric)
    ax.set_title(f'Learning curve — {dataset}')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f'curve_{dataset}.png', dpi=200)
    plt.close(fig)
    return True


def run_main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = C.load_results(a.roots)
    override = dict(kv.split('=') for kv in a.metric or [])
    md = ['# Kết quả tổng hợp (phần C)', '',
          'Quy ước: mean ± sample std (ddof=1) qua các lượt; "advantage" > 0 nghĩa là mô hình A tốt hơn B.', '']
    summary = C.summary_table(df, 'full')
    summary.to_csv(out / 'summary_full_all_metrics.csv', index=False)
    all_pairs, gaps = [], []
    for ds in sorted(df.dataset.unique()):
        metric = C.metric_for(ds, override)
        md += [f'## {ds} — metric chính: {metric}', '']
        s = summary[(summary.dataset == ds) & (summary.metric == metric)].copy()
        s['mean ± std'] = s.apply(C.format_mean_std, axis=1)
        s = s.sort_values('mean', ascending=C.lower_is_better(metric))[['display', 'mean ± std', 'count']]
        md += [C.to_markdown(s), '']
        plot_full(summary, ds, metric, out)
        pc = C.paired_comparisons(df, ds, metric, 'full')
        if len(pc):
            all_pairs.append(pc)
            show = pc[['model_a', 'model_b', 'n_pairs', 'advantage_a', 'ci_low', 'ci_high', 'win_rate_a',
                       'wilcoxon_p', 'wilcoxon_p_holm', 'corrected_t_p', 'corrected_t_p_holm']]
            md += ['Kiểm định cặp (full):', '', C.to_markdown(show), '']
            if pc.n_pairs.min() < 6:
                md += [f'> Cảnh báo: n={int(pc.n_pairs.min())} lượt; Wilcoxon hai phía không thể đạt p<0.05.', '']
        gp = C.gap_by_size(df, ds, metric)
        if len(gp):
            gaps.append(gp)
            md += ['DL tốt nhất vs GBDT tốt nhất theo kích thước dữ liệu:', '', C.to_markdown(gp), '']
        plot_curve(df, ds, metric, out)
    if all_pairs:
        pd.concat(all_pairs).to_csv(out / 'paired_comparisons.csv', index=False)
    if gaps:
        pd.concat(gaps).to_csv(out / 'gap_by_size.csv', index=False)
    ranks = C.average_ranks(df, 'full', metric_override=override)
    if len(ranks):
        ranks.reset_index(names='model').to_csv(out / 'average_ranks.csv', index=False)
        md += ['## Hạng trung bình qua các dataset (chỉ mô tả; 3 dataset không đủ cho Friedman/Nemenyi)', '',
               C.to_markdown(ranks.reset_index(names='model')), '']
    (out / 'report_tables.md').write_text('\n'.join(md), encoding='utf-8')
    print('\n'.join(md))
    print(f'\nĐã ghi vào {out}/')


def run_variants(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    roots = {kv.split('=')[0]: Path(kv.split('=', 1)[1]) for kv in a.variant}
    summ, tests = C.variants_table(roots, a.models, a.metric)
    summ['mean ± std'] = summ.apply(C.format_mean_std, axis=1)
    wide = summ.pivot(index='model', columns='variant', values='mean ± std')
    wide.reset_index().to_csv(out / f'variants_{a.dataset}.csv', index=False)
    tests.to_csv(out / f'variants_tests_{a.dataset}.csv', index=False)
    text = ['## Biến thể đặc trưng', '', C.to_markdown(wide.reset_index()), '',
            'Mức giảm so với baseline (drop>0: bỏ đặc trưng làm tệ đi):', '', C.to_markdown(tests), '']
    (out / f'variants_{a.dataset}.md').write_text('\n'.join(text), encoding='utf-8')
    print('\n'.join(text))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    m = sub.add_parser('main')
    m.add_argument('--roots', nargs='+', required=True)
    m.add_argument('--out', required=True)
    m.add_argument('--metric', nargs='*', help='ghi đè metric chính, ví dụ students=accuracy')
    v = sub.add_parser('variants')
    v.add_argument('--dataset', required=True)
    v.add_argument('--variant', nargs='+', required=True, help='tên=thư_mục; baseline tên "all"')
    v.add_argument('--models', nargs='*')
    v.add_argument('--metric')
    v.add_argument('--out', required=True)
    a = p.parse_args()
    run_main(a) if a.mode == 'main' else run_variants(a)
