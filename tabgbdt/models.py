"""XGBoost, LightGBM and CatBoost with validation early stopping. XGBoost/CatBoost use the GPU when device is cuda; LightGBM always runs on CPU."""
import numpy as np
from .preprocess import TreePreprocessor

MODEL_NAMES = ['xgboost', 'lightgbm', 'catboost']


class GBDTModel:
    def __init__(self, name, task, cat_cols, params=None, seed=0, device='cpu', n_classes=None):
        if name not in MODEL_NAMES:
            raise ValueError(name)
        if task not in ('binary', 'multiclass', 'regression'):
            raise ValueError(task)
        self.name, self.task, self.cat_cols = name, task, list(cat_cols)
        self.params, self.seed = dict(params or {}), seed
        self.device = str(device)
        self.use_gpu = self.device.startswith('cuda')          # chỉ 'cuda'/'cuda:N' bật GPU; cpu/mps -> CPU
        self.gpu_id = self.device.split(':')[1] if ':' in self.device else '0'

    def fit(self, X_tr, y_tr, X_val, y_val):
        self.prep = TreePreprocessor(self.cat_cols, native=self.name == 'catboost').fit(X_tr)
        tr, va = self.prep.transform(X_tr), self.prep.transform(X_val)
        p = self.params.copy()
        patience = p.pop('patience', 30)
        trees = p.pop('n_estimators', 1000)
        threads = p.pop('n_jobs', 4)
        reg = self.task == 'regression'
        if self.name == 'xgboost':
            from xgboost import XGBClassifier, XGBRegressor
            cls = XGBRegressor if reg else XGBClassifier
            gpu = {'device': 'cuda'} if self.use_gpu else {}
            self.model_ = cls(n_estimators=trees, tree_method='hist', n_jobs=threads, **gpu,
                              random_state=self.seed, early_stopping_rounds=patience,
                              eval_metric='rmse' if reg else ('logloss' if self.task == 'binary' else 'mlogloss'), **p)
            self.model_.fit(tr, y_tr, eval_set=[(va, y_val)], verbose=False)
            self.best_iteration_ = int(self.model_.best_iteration) + 1
        elif self.name == 'lightgbm':
            import lightgbm as lgb
            cls = lgb.LGBMRegressor if reg else lgb.LGBMClassifier
            self.model_ = cls(n_estimators=trees, n_jobs=threads, random_state=self.seed,
                              verbosity=-1, subsample_freq=1, **p)
            self.model_.fit(tr, y_tr, eval_set=[(va, y_val)], callbacks=[lgb.early_stopping(patience, verbose=False)])
            self.best_iteration_ = int(self.model_.best_iteration_)
        else:
            from catboost import CatBoostClassifier, CatBoostRegressor
            cls = CatBoostRegressor if reg else CatBoostClassifier
            gpu = {'task_type': 'GPU', 'devices': self.gpu_id} if self.use_gpu else {}
            self.model_ = cls(iterations=trees, thread_count=threads, random_seed=self.seed, **gpu,
                              loss_function='RMSE' if reg else ('Logloss' if self.task == 'binary' else 'MultiClass'),
                              cat_features=self.cat_cols, allow_writing_files=False, verbose=False, **p)
            self.model_.fit(tr, y_tr, eval_set=(va, y_val), early_stopping_rounds=patience, use_best_model=True)
            self.best_iteration_ = int(self.model_.get_best_iteration()) + 1
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(self.prep.transform(X))).reshape(-1)

    def predict_proba(self, X):
        if self.task == 'regression':
            raise ValueError('predict_proba is only defined for classification')
        return np.asarray(self.model_.predict_proba(self.prep.transform(X)))


def get_model(name, task, cat_cols, params=None, seed=0, device='cpu', n_classes=None):
    return GBDTModel(name, task, cat_cols, params, seed, device, n_classes)
