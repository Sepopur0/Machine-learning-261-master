"""Nhóm so sánh chính thức cho báo cáo chung (đề xuất của phần C, cần nhóm xác nhận).

  python scripts/official_comparisons.py \
     --roots results/all/credit_g_gbdt results/all/credit_g_dl results/all/house_sales results/all/students_main \
     --variant all=results/all/students_main numeric_only=results/all/students_numeric_only \
               categorical_only=results/all/students_categorical_only no_sem2=results/all/students_no_sem2 \
               no_sem=results/all/students_no_sem \
     --out report/part_c/official

Nguyên tắc chọn cặp (không dựa vào điểm test):
  * Đại diện mỗi nhóm = mô hình có điểm validation thấp nhất trong bước tuning (best.json, log-loss hoặc RMSE trên
    validation của split tuning). Điểm này không dùng dữ liệu test. TabPFN không tuning nên là đại diện riêng.
  * RQ1 (mỗi dataset, mức full)  : DL vs GBDT, TabPFN vs GBDT, TabPFN vs DL. Holm trên 3 phép thử / dataset.
  * RQ2 (learning curve)         : cùng 3 phép thử ở từng mức dữ liệu, đại diện chọn trong các mô hình CÓ ở mọi mức;
                                   Holm theo từng phép thử trên các mức.
  * RQ3 (Students, biến thể)     : thay đổi của (mô hình - GBDT) so với biến thể 'all'; Holm trên mọi phép thử.
Quy tắc kết luận: "có ý nghĩa" khi corrected t-test sau Holm < 0,05. Wilcoxon + Holm chỉ để kiểm tra độ vững
(Wilcoxon không hiệu chỉnh chồng lặp CV nên dễ báo dương tính giả). Không suy ra "tương đương" từ p lớn.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from experiments import compare as C
from experiments.summarize import holm

ALPHA = 0.05


def val_scores(roots):
    """model -> điểm validation tốt nhất (thấp hơn là tốt) cho từng dataset."""
    out = {}
    for r in roots:
        m = json.loads((Path(r) / 'manifest.json').read_text())['config']
        for p in glob.glob(str(Path(r) / 'trials' / '*_00' / 'best.json')):
            model = Path(p).parent.name[:-3]
            out.setdefault(m['dataset'], {})[model] = json.loads(Path(p).read_text())['score']
    return out


def pick(scores, candidates, available):
    c = [m for m in candidates if m in scores and m in available]
    return min(c, key=scores.get) if c else None


def piv(df, ds, size, metric):
    d = df[(df.dataset == ds) & (df.train_size == size) & (df.metric == metric)]
    return d.pivot(index='run_id', columns='model', values='value'), float((d.n_test / d.n_train).mean())


def one_test(df, ds, size, a, b):
    metric = C.PRIMARY[ds]
    p, ratio = piv(df, ds, size, metric)
    if a not in p or b not in p:
        return None
    sub = p[[a, b]].dropna()
    t = C.paired_test(sub[a], sub[b], ratio, C.lower_is_better(metric))
    return dict(dataset=ds, size=size, model_a=a, model_b=b, metric=metric, **{k: t[k] for k in (
        'n_pairs', 'mean_a', 'mean_b', 'advantage_a', 'ci_low', 'ci_high', 'wilcoxon_p', 'corrected_t_p')})


def verdict(r):
    c, w = r['corrected_t_p_holm'] < ALPHA, r['wilcoxon_p_holm'] < ALPHA
    if c and w:
        return 'có ý nghĩa (vững)'
    if c:
        return 'có ý nghĩa (chỉ corrected t)'
    if w:
        return 'không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp)'
    return 'không đủ bằng chứng'


def apply_holm(rows, keys):
    df = pd.DataFrame(rows)
    for col in ('wilcoxon_p', 'corrected_t_p'):
        df[col + '_holm'] = df.groupby(keys)[col].transform(lambda s: holm(s))
    df['verdict'] = df.apply(verdict, axis=1)
    return df


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = C.load_results(a.roots)
    vs = val_scores(a.roots)
    plan, rq1, rq2, sens = {}, [], [], []
    for ds in sorted(df.dataset.unique()):
        sub = df[(df.dataset == ds) & (df.metric == C.PRIMARY[ds])]
        sizes = sorted(sub.train_size.unique(), key=lambda s: float('inf') if s == 'full' else float(s))
        avail_full = set(sub[sub.train_size == 'full'].model)
        have_all = set.intersection(*[set(sub[sub.train_size == s].model) for s in sizes])
        dl, gb = pick(vs[ds], C.DL, avail_full), pick(vs[ds], C.GBDT, avail_full)
        dl2, gb2 = pick(vs[ds], C.DL, have_all), pick(vs[ds], C.GBDT, have_all)
        plan[ds] = dict(metric=C.PRIMARY[ds], validation_scores=vs[ds], rq1_dl=dl, rq1_gbdt=gb,
                        rq2_dl=dl2 if len(sizes) > 1 else None, rq2_gbdt=gb2 if len(sizes) > 1 else None, sizes=sizes)
        for lab, x, y in [('DL vs GBDT', dl, gb), ('TabPFN vs GBDT', 'tabpfn', gb), ('TabPFN vs DL', 'tabpfn', dl)]:
            r = one_test(df, ds, 'full', x, y)
            if r:
                rq1.append(dict(rq='RQ1', contrast=lab, **r))
        if ds == 'house_sales':   # TabPFN dùng đủ dữ liệu hơn (nhạy cảm, ngoài họ Holm)
            r = one_test(df, ds, 'full', 'tabpfn_bagging', gb)
            if r:
                sens.append(dict(rq='nhạy cảm', contrast='TabPFN bagging vs GBDT', **r))
        if len(sizes) > 1 and dl2 and gb2:
            for s in sizes:
                for lab, x, y in [('DL vs GBDT', dl2, gb2), ('TabPFN vs GBDT', 'tabpfn', gb2), ('TabPFN vs DL', 'tabpfn', dl2)]:
                    r = one_test(df, ds, s, x, y)
                    if r:
                        rq2.append(dict(rq='RQ2', contrast=lab, **r))
    t1 = apply_holm(rq1, ['dataset'])
    t2 = apply_holm(rq2, ['dataset', 'contrast']) if rq2 else pd.DataFrame()
    t_sens = pd.DataFrame(sens)

    # RQ3 (Students)
    t3 = pd.DataFrame()
    if a.variant:
        roots = {kv.split('=')[0]: kv.split('=', 1)[1] for kv in a.variant}
        frames = {k: C.load_results([v]) for k, v in roots.items()}
        ds = 'students'
        metric = C.PRIMARY[ds]
        lower = C.lower_is_better(metric)
        avail = set.intersection(*[set(f[f.train_size == 'full'].model) for f in frames.values()])
        ref = pick(vs[ds], C.GBDT, avail)
        dl3 = pick(vs[ds], C.DL, avail)
        adv, ratio = {}, 0.25
        for k, f in frames.items():
            p = f[(f.train_size == 'full') & (f.metric == metric)].pivot(index='run_id', columns='model', values='value')
            for m in (dl3, 'tabpfn'):
                adv[(k, m)] = (p[ref] - p[m]) if lower else (p[m] - p[ref])
        rows = []
        for (k, m), s in adv.items():
            if k == 'all':
                continue
            t = C.paired_test(adv[('all', m)], s, ratio, lower_better=False)
            rows.append(dict(rq='RQ3', contrast=f'{m} - {ref}: thay đổi so với all', dataset=ds, size='full',
                             model_a=m, model_b=ref, variant=k, metric=metric, gap_all=float(adv[('all', m)].mean()),
                             gap_variant=float(s.mean()), **{x: t[x] for x in (
                                 'n_pairs', 'advantage_a', 'ci_low', 'ci_high', 'wilcoxon_p', 'corrected_t_p')}))
        t3 = apply_holm(rows, ['dataset'])
        plan['students_rq3'] = dict(gbdt_reference=ref, dl=dl3, variants=list(roots))

    (out / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    for n, t in [('rq1_full.csv', t1), ('rq2_learning_curve.csv', t2), ('sensitivity.csv', t_sens), ('rq3_variants.csv', t3)]:
        if len(t):
            t.to_csv(out / n, index=False)
    cols = ['dataset', 'size', 'contrast', 'model_a', 'model_b', 'advantage_a', 'ci_low', 'ci_high',
            'wilcoxon_p_holm', 'corrected_t_p_holm', 'verdict']
    md = ['# Kết quả theo nhóm so sánh chính thức (đề xuất)', '',
          'advantage > 0: mô hình A tốt hơn B (đã đổi dấu với metric thấp-tốt-hơn). CI 95% từng cặp, hiệu chỉnh chồng lặp CV, không đồng thời.', '',
          '## Đại diện mỗi nhóm (chọn theo điểm validation khi tuning, không dùng test)', '',
          '```json', json.dumps({k: {x: v for x, v in d.items() if x != 'validation_scores'} for k, d in plan.items()},
                                ensure_ascii=False, indent=1), '```', '', '## RQ1 (mức full)', '', C.to_markdown(t1[cols]), '']
    if len(t_sens):
        md += ['## Nhạy cảm (ngoài họ Holm)', '', C.to_markdown(t_sens[cols[:8]]), '']
    if len(t2):
        md += ['## RQ2: theo kích thước dữ liệu', '', C.to_markdown(t2[cols]), '']
    if len(t3):
        c3 = ['variant', 'model_a', 'model_b', 'gap_all', 'gap_variant', 'advantage_a', 'ci_low', 'ci_high',
              'wilcoxon_p_holm', 'corrected_t_p_holm', 'verdict']
        md += ['## RQ3: thay đổi khoảng cách (mô hình - GBDT) giữa biến thể và "all"', '', C.to_markdown(t3[c3]), '']
    (out / 'official_tables.md').write_text('\n'.join(md), encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--roots', nargs='+', required=True)
    p.add_argument('--variant', nargs='+')
    p.add_argument('--out', required=True)
    main(p.parse_args())
