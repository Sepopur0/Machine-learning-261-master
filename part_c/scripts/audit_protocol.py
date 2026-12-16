"""Kiểm tra tự động giao thức giữa kết quả của A, B, C (chạy được không cần GPU hay dữ liệu OpenML).

  python scripts/audit_protocol.py results/all/credit_g_gbdt results/all/credit_g_dl \
         results/all/house_sales results/all/students_main

Kiểm: (1) khóa giao thức khác nhau giữa các thư mục cùng dataset, (2) n_train/n_test khớp giữa các mô hình theo run_id
(bằng chứng cùng split), (3) mỗi nghiên cứu Optuna đủ số trial, (4) file split và data_audit có trong repo,
(5) mức learning curve của từng mô hình, (6) số mẫu TabPFN thực sự được fit.
Thoát với mã 1 nếu có LỖI; CẢNH BÁO không làm thoát lỗi.
"""
import glob
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import compare as C

STRICT = ['n_trials', 'n_splits', 'n_repeats', 'seed', 'val_fraction', 'tuning_mode', 'house_source_scale']
SOFT = ['max_epochs', 'patience', 'batch_size', 'n_estimators', 'tabpfn_max_train', 'n_bags']


def main(roots):
    errors, warns = [], []
    cfgs, dfs = {}, {}
    for r in roots:
        m = json.loads((Path(r) / 'manifest.json').read_text())
        cfgs[r] = m['config']
        dfs[r] = C.load_results([r])
    by_ds = {}
    for r, c in cfgs.items():
        by_ds.setdefault(c['dataset'], []).append(r)

    print('== 1. Khóa giao thức giữa các thư mục cùng dataset')
    for ds, rs in by_ds.items():
        for k in STRICT:
            vals = {cfgs[r].get(k) for r in rs}
            if len(vals) > 1:
                errors.append(f'{ds}: khóa {k} khác nhau giữa {rs}: {vals}')
        fps = {json.dumps(json.loads((Path(r) / "manifest.json").read_text())['fingerprint']) for r in rs}
        if len(fps) > 1:
            errors.append(f'{ds}: fingerprint dữ liệu khác nhau giữa {rs}')
    sets = {k: {c['dataset']: c.get(k) for c in cfgs.values()} for k in SOFT}
    for k, v in sets.items():
        if len({str(x) for x in v.values()}) > 1:
            warns.append(f'{k} khác nhau giữa các dataset: {v} (hợp lệ nhưng phải nêu trong báo cáo; xếp hạng liên dataset bị ảnh hưởng)')

    print('== 2. Ghép cặp theo run_id (n_train, n_test)')
    for ds, rs in by_ds.items():
        d = pd.concat([dfs[r] for r in rs])
        d = d[d.metric == C.PRIMARY[ds]]
        g = d.groupby(['train_size', 'run_id']).agg(a=('n_train', 'nunique'), b=('n_test', 'nunique'))
        bad = int(((g.a > 1) | (g.b > 1)).sum())
        if bad:
            errors.append(f'{ds}: {bad} (train_size, run_id) có n_train/n_test không khớp giữa các mô hình')
        cnt = d.groupby(['model', 'train_size']).run_id.nunique().unstack()
        full = cnt.get('full')
        if full is not None and full.nunique() > 1:
            errors.append(f'{ds}: số lượt full khác nhau giữa mô hình: {full.to_dict()}')

    print('== 3. Số trial Optuna')
    for r, c in cfgs.items():
        for d in glob.glob(str(Path(r) / 'trials' / '*') + '/'):
            n = len([p for p in glob.glob(d + '*.json') if 'best' not in p])
            if n != c['n_trials']:
                errors.append(f'{r}: {Path(d).name} có {n} trial, cấu hình yêu cầu {c["n_trials"]}')

    print('== 4. File split và data_audit')
    for ds in by_ds:
        name = {'credit_g': 'credit_g', 'house_sales': 'house_sales', 'students': 'students'}[ds]
        if not (ROOT / 'splits' / f'{name}.json').exists():
            warns.append(f'splits/{name}.json KHÔNG có trong repo (split tái tạo được từ seed nhưng chưa được khóa/commit)')
        if not (ROOT / 'results' / 'data_audit' / f'{name}.json').exists():
            warns.append(f'results/data_audit/{name}.json KHÔNG có trong repo (chưa có bằng chứng kiểm tra dữ liệu)')

    print('== 5. Learning curve: mô hình nào có mức nào')
    for ds, rs in by_ds.items():
        d = pd.concat([dfs[r] for r in rs])
        d = d[d.metric == C.PRIMARY[ds]]
        sizes = d.groupby('model').train_size.apply(lambda s: sorted(set(s), key=lambda x: float('inf') if x == 'full' else float(x)))
        allsizes = set().union(*map(set, sizes))
        for m, s in sizes.items():
            if set(s) != allsizes:
                warns.append(f'{ds}: {m} chỉ có mức {s}, các mô hình khác có {sorted(allsizes, key=lambda x: float("inf") if x == "full" else float(x))}'
                             ' -> so sánh theo kích thước chỉ dùng được mô hình có ở mọi mức')

    print('== 6. Số mẫu TabPFN thực sự fit')
    for r in roots:
        recs = [json.loads(Path(p).read_text()) for p in glob.glob(str(Path(r) / 'records' / 'tabpfn*.json'))]
        if recs:
            full = max(x['n_fit'] for x in recs)
            fit = max(x['actual_fit_samples'] for x in recs)
            if fit < 0.9 * full:
                warns.append(f'{cfgs[r]["dataset"]}: TabPFN chỉ fit tối đa {fit} mẫu trong khi tập fit đầy đủ có {full} '
                             f'(giới hạn tabpfn_max_train={cfgs[r].get("tabpfn_max_train")}) -> không so sánh TabPFN với mô hình dùng đủ dữ liệu như thể cùng điều kiện')

    for e in errors:
        print('LỖI    ', e)
    for w in warns:
        print('CẢNH BÁO', w)
    if not errors:
        print('Không có LỖI giao thức.')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:] or sys.exit(__doc__)))
