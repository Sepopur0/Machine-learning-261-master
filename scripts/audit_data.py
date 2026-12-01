"""Download, cache and inspect the datasets needed by member B."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.house_data import load_cached, audit

if __name__ == '__main__':
    root = Path('results/data_audit')
    root.mkdir(parents=True, exist_ok=True)
    for name in ['credit_g', 'house_sales']:
        result = audit(load_cached(name))
        (root / f'{name}.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
