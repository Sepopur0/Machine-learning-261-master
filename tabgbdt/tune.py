"""Equal trial budgets; minimize validation RMSE or log-loss."""
import numpy as np
import optuna
from sklearn.metrics import log_loss, mean_squared_error
from .models import get_model


def suggest(name, trial):
    p = {'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True)}
    if name == 'catboost':
        return dict(p, depth=trial.suggest_int('depth', 3, 8),
                    l2_leaf_reg=trial.suggest_float('l2_leaf_reg', 1, 30, log=True),
                    random_strength=trial.suggest_float('random_strength', 0, 2),
                    bagging_temperature=trial.suggest_float('bagging_temperature', 0, 2),
                    border_count=trial.suggest_categorical('border_count', [32, 64, 128]))
    p.update(subsample=trial.suggest_float('subsample', 0.6, 1),
             colsample_bytree=trial.suggest_float('colsample_bytree', 0.6, 1),
             reg_alpha=trial.suggest_float('reg_alpha', 1e-6, 10, log=True),
             reg_lambda=trial.suggest_float('reg_lambda', 1e-3, 10, log=True))
    if name == 'xgboost':
        return dict(p, max_depth=trial.suggest_int('max_depth', 3, 8),
                    min_child_weight=trial.suggest_float('min_child_weight', 1, 20, log=True))
    if name == 'lightgbm':
        return dict(p, num_leaves=trial.suggest_int('num_leaves', 15, 63),
                    min_child_samples=trial.suggest_int('min_child_samples', 10, 60))
    raise ValueError(name)


def tune(name, task, cat_cols, X_tr, y_tr, X_val, y_val, n_trials=20,
         seed=0, fixed=None, study_path=None, **kwargs):
    if n_trials < 1:
        raise ValueError('n_trials must be positive')
    fixed = fixed or {}
    def objective(trial):
        m = get_model(name, task, cat_cols, {**suggest(name, trial), **fixed}, seed)
        m.fit(X_tr, y_tr, X_val, y_val)
        trial.set_user_attr('best_iteration', m.best_iteration_)
        if task == 'regression':
            return float(np.sqrt(mean_squared_error(y_val, m.predict(X_val))))
        proba = m.predict_proba(X_val)
        return float(log_loss(y_val, proba, labels=np.arange(proba.shape[1])))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    if study_path:
        study.trials_dataframe().to_csv(study_path, index=False)
    return {**study.best_params, **fixed}
