"""Run MLP numerical embeddings and optionally TabPFN/bagging in a shared experiment."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.runner import main
if __name__ == '__main__':
    main(default_dataset='house_sales', default_models=['mlp', 'mlp_ple'])
