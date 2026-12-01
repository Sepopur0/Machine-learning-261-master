"""Dispatch all models without changing member A's public interface."""
import numpy as np
from tabgbdt.models import MODEL_NAMES as GBDT_NAMES, get_model as get_gbdt
from tabdl.models import MODEL_NAMES as DL_NAMES, get_model as get_dl
from .numerical_embeddings import NumericalMLPModel
from tabdl.models import TabPFNModel

MODEL_NAMES = GBDT_NAMES + DL_NAMES + ['mlp_ple', 'tabpfn_bagging']


class VersionedTabPFN(TabPFNModel):
    """Pin the checkpoint family instead of depending on the package's moving default."""
    def fit(self, X_tr, y_tr, X_val=None, y_val=None):
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn.constants import ModelVersion
        if len(y_tr) > self.max_train:
            if self.task == 'regression':
                idx = np.random.RandomState(self.seed).choice(len(y_tr), self.max_train, replace=False)
            else:
                from sklearn.model_selection import train_test_split
                idx, _ = train_test_split(np.arange(len(y_tr)), train_size=self.max_train,
                                          stratify=y_tr, random_state=self.seed)
            X_tr, y_tr = X_tr.iloc[idx], np.asarray(y_tr)[idx]
        encoded = self._encode(X_tr, fit=True)
        n_num = encoded.shape[1] - len(self.cat_cols)
        cls = TabPFNRegressor if self.task == 'regression' else TabPFNClassifier
        kw = dict(device=self.device, random_state=self.seed,
                  categorical_features_indices=list(range(n_num, encoded.shape[1])))
        if self.n_estimators:
            kw['n_estimators'] = self.n_estimators
        if 'model_path' in self.params:
            self.model_ = cls(model_path=self.params['model_path'], **kw)
        else:
            self.model_ = cls.create_default_for_version(ModelVersion(self.params.get('model_version', 'v2')), **kw)
        self.model_.fit(encoded, y_tr)
        return self


class TabPFNBagging:
    def __init__(self, task, cat_cols, params, seed, device):
        self.task, self.cat_cols, self.params, self.seed, self.device = task, cat_cols, params, seed, device

    def fit(self, X_tr, y_tr, X_val, y_val):
        self.models_ = []
        count = self.params.get('n_bags', 3)
        size = min(self.params.get('max_train', 10000), len(X_tr))
        if count < 1 or size < 1:
            raise ValueError('n_bags and max_train must be positive')
        for i in range(count):
            rng = np.random.RandomState(self.seed + i)
            if self.task != 'regression' and size < len(X_tr):
                from sklearn.model_selection import train_test_split
                idx, _ = train_test_split(np.arange(len(X_tr)), train_size=size,
                    stratify=y_tr, random_state=self.seed + i)
            else:
                idx = rng.choice(len(X_tr), size, replace=False)
            model = VersionedTabPFN(self.task, self.cat_cols, self.params,
                                    self.seed + i, self.device)
            model.fit(X_tr.iloc[idx], np.asarray(y_tr)[idx], X_val, y_val)
            self.models_.append(model)
        return self

    def predict(self, X):
        if self.task != 'regression':
            return self.predict_proba(X).argmax(axis=1)
        return np.mean([m.predict(X) for m in self.models_], axis=0)

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)


def get_model(name, task, cat_cols, params=None, seed=0, device='cpu', n_classes=None):
    if name in GBDT_NAMES:
        return get_gbdt(name, task, cat_cols, params, seed, device, n_classes)
    if name == 'mlp_ple':
        return NumericalMLPModel(task, cat_cols, params, seed, device, n_classes)
    if name == 'tabpfn_bagging':
        return TabPFNBagging(task, cat_cols, params or {}, seed, device)
    if name == 'tabpfn':
        return VersionedTabPFN(task, cat_cols, params, seed, device)
    if name in DL_NAMES:
        return get_dl(name, task, cat_cols, params, seed, device, n_classes)
    raise ValueError(f'Unknown model: {name}')
