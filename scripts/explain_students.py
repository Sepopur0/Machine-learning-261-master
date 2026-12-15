"""Giải thích mô hình trên Students: độ quan trọng đặc trưng theo SHAP của CatBoost (tích hợp sẵn).

Huấn luyện CatBoost trên 1 split (mặc định run 0) bằng đúng tham số đã tune trong
<root>/trials/catboost_00/best.json, rồi tính mean |SHAP| theo từng lớp trên tập test.
Chỉ là phân tích diễn giải (không phải kiểm định); 1 split nên cần ghi rõ trong báo cáo.

  python scripts/explain_students.py --root results/part_c/students_main --out report/part_c/explain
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
from catboost import CatBoostClassifier, Pool
from tabdl.data import load_splits, train_val_split
from experiments.house_data import load_cached
from experiments.feature_subsets import select_features


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--out', default='report/part_c/explain')
    p.add_argument('--run-id', type=int, default=0)
    p.add_argument('--top', type=int, default=15)
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((root / 'manifest.json').read_text())['config']
    ds = load_cached(cfg['dataset'])
    splits = load_splits(Path(cfg['split_dir']) / f"{cfg['dataset']}.json")
    tr_all, te = splits[a.run_id]
    ds = select_features(ds, cfg.get('feature_set', 'all'), cfg.get('drop_feature_prefixes', []))
    tr, va = train_val_split(ds, tr_all, cfg['val_fraction'], cfg['seed'] + a.run_id)
    best = json.loads((root / 'trials' / 'catboost_00' / 'best.json').read_text())['params']
    print('Tham số CatBoost đã tune:', best)
    from tabgbdt.models import get_model
    model = get_model('catboost', ds.task, ds.cat_cols, best, cfg['seed'] + a.run_id, cfg['device'], len(ds.classes))
    model.fit(ds.X.iloc[tr], ds.y[tr], ds.X.iloc[va], ds.y[va])
    cb = model.model_
    Xte = model.prep.transform(ds.X.iloc[te])          # CatBoost native: DataFrame, cột phân loại giữ dạng chuỗi
    pool = Pool(Xte, cat_features=[c for c in ds.cat_cols if c in Xte.columns] or None)
    shap = cb.get_feature_importance(pool, type='ShapValues')      # (n, K, d+1) với đa lớp
    shap = shap[:, :, :-1]
    names = list(Xte.columns)
    imp = pd.DataFrame(np.abs(shap).mean(axis=0), index=ds.classes, columns=names).T
    imp['overall'] = imp.mean(axis=1)
    imp = imp.sort_values('overall', ascending=False)
    imp.to_csv(out / 'students_shap_importance.csv')
    top = imp.head(a.top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(top) + 1.5))
    left = np.zeros(len(top))
    for cls in ds.classes:
        ax.barh(top.index, top[cls], left=left, label=str(cls))
        left += top[cls].to_numpy()
    ax.set_xlabel('mean |SHAP| (tập test của split %d)' % a.run_id)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'students_shap_top.png', dpi=200)
    print(imp.head(a.top).round(4).to_string())


if __name__ == '__main__':
    main()
