import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.runner import main
if __name__ == '__main__':
    main(default_dataset='credit_g', default_models=['xgboost', 'lightgbm', 'catboost'])
