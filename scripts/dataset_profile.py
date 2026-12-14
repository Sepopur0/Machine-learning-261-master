"""Bảng thuộc tính dataset (phục vụ phân tích "khi nào DL thắng GBDT": kích thước, tính không đồng nhất).

  python scripts/dataset_profile.py --datasets credit_g students house_sales --out report/part_c/dataset_profile
Dùng cache dữ liệu của runner (data_cache/part_b/<tên>); nếu chưa có sẽ tải từ OpenML.
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from experiments.house_data import load_cached


def profile(ds):
    X = ds.X
    cat = [c for c in ds.cat_cols if c in X.columns]
    num = [c for c in X.columns if c not in cat]
    skew = X[num].skew().abs() if num else pd.Series(dtype=float)
    row = dict(dataset=ds.name, task=ds.task, n_samples=len(X), n_features=X.shape[1],
               n_numeric=len(num), n_categorical=len(cat), pct_categorical=100 * len(cat) / X.shape[1],
               max_cardinality=int(max([X[c].nunique() for c in cat], default=0)),
               mean_abs_skew_numeric=float(skew.mean()) if len(skew) else np.nan,
               pct_missing=float(100 * X.isna().to_numpy().mean()),
               n_classes=len(ds.classes) if ds.classes else np.nan)
    if ds.task != 'regression':
        freq = np.bincount(ds.y) / len(ds.y)
        row['minority_pct'] = float(100 * freq.min())
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['credit_g', 'students', 'house_sales'])
    p.add_argument('--out', default='report/part_c/dataset_profile')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([profile(load_cached(n)) for n in a.datasets])
    table.to_csv(out / 'dataset_profile.csv', index=False)
    print(table.round(2).to_string(index=False))
