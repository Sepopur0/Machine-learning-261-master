"""Dataset cache and explicit House target scale, independent of model choice."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tabdl.data import Dataset, load_dataset


def load_cached(name, cache_dir='data_cache'):
    root = Path(cache_dir) / 'part_b' / name
    meta_path = root / 'metadata.json'
    if meta_path.exists():
        m = json.loads(meta_path.read_text())
        X = pd.read_parquet(root / 'features.parquet')
        y = np.load(root / 'target.npy', allow_pickle=False)
        return Dataset(name, X, y, m['cat_cols'], m['task'], m['classes'])
    ds = load_dataset(name, cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    ds.X.to_parquet(root / 'features.parquet', index=False)
    np.save(root / 'target.npy', ds.y, allow_pickle=False)
    meta_path.write_text(json.dumps(dict(cat_cols=ds.cat_cols, task=ds.task,
                                         classes=ds.classes), indent=2))
    return ds


def fingerprint(ds):
    h = hashlib.sha256(pd.util.hash_pandas_object(ds.X, index=True).values.tobytes())
    h.update(np.asarray(ds.y).tobytes())
    h.update(json.dumps([list(ds.X.columns), ds.cat_cols, ds.task, ds.classes]).encode())
    return h.hexdigest()


class HouseTarget:
    """Scale must be established from the source, never guessed during fitting."""
    def __init__(self, source_scale):
        if source_scale not in ('raw', 'log'):
            raise ValueError('House source scale must be raw or log')
        self.source_scale = source_scale

    def transform(self, y):
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).all():
            raise ValueError('Non-finite House target')
        if self.source_scale == 'raw':
            if (y <= 0).any():
                raise ValueError('Raw prices must be positive')
            return np.log(y)
        return y.copy()

    @staticmethod
    def inverse(y):
        out = np.exp(np.asarray(y, dtype=float))
        if not np.isfinite(out).all():
            raise ValueError('Non-finite price prediction after exp')
        return out


def house_metrics(y_log, pred_log):
    yt, yp = HouseTarget.inverse(y_log), HouseTarget.inverse(pred_log)
    return dict(rmse=float(np.sqrt(mean_squared_error(y_log, pred_log))),
                mae_log=float(mean_absolute_error(y_log, pred_log)),
                r2_log=float(r2_score(y_log, pred_log)),
                rmse_raw=float(np.sqrt(mean_squared_error(yt, yp))),
                mae_raw=float(mean_absolute_error(yt, yp)), r2_raw=float(r2_score(yt, yp)))


def audit(ds):
    numeric = [c for c in ds.X if c not in ds.cat_cols]
    return dict(dataset=ds.name, fingerprint=fingerprint(ds), n_samples=len(ds.y),
                n_features=ds.X.shape[1], categorical=ds.cat_cols, numerical=numeric,
                missing_cells=int(ds.X.isna().sum().sum()),
                duplicate_feature_rows=int(ds.X.duplicated().sum()),
                cardinality={c: int(ds.X[c].nunique()) for c in ds.cat_cols},
                classes=ds.classes,
                target_summary=pd.Series(ds.y).describe().to_dict(),
                class_counts=None if ds.task == 'regression' else pd.Series(ds.y).value_counts().to_dict())
