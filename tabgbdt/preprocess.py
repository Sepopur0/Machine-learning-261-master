"""Train-only encoding. CatBoost keeps strings; other trees use one-hot."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


class TreePreprocessor:
    def __init__(self, cat_cols, native=False):
        self.cat_cols = list(cat_cols)
        self.native = native

    def _cats(self, X):
        return X[self.cat_cols].astype('string').fillna('__MISSING__').astype(str)

    def fit(self, X):
        self.columns_ = list(X.columns)
        self.num_cols_ = [c for c in self.columns_ if c not in self.cat_cols]
        self.medians_ = X[self.num_cols_].median().fillna(0)
        if self.cat_cols and not self.native:
            self.encoder_ = OneHotEncoder(handle_unknown='ignore', sparse_output=False,
                                          dtype=np.float32).fit(self._cats(X))
        return self

    def transform(self, X):
        X = X[self.columns_]
        nums = X[self.num_cols_].fillna(self.medians_).astype(float)
        if self.native:
            out = nums.copy()
            for c in self.cat_cols:
                out[c] = self._cats(X)[c]
            return out[self.columns_]
        parts = [nums.to_numpy(dtype=np.float32)]
        if self.cat_cols:
            parts.append(self.encoder_.transform(self._cats(X)))
        return np.concatenate(parts, axis=1)
