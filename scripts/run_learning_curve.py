import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.runner import main
if __name__ == '__main__':
    main(default_dataset='house_sales', default_sizes=['1000', '2000', '5000', '10000', 'full'])
