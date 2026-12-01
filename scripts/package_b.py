"""Package source for Colab, excluding local environments, datasets and experiment output."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    output = root / 'output' / 'part_b_source.zip'
    output.parent.mkdir(exist_ok=True)
    excluded = {'.git', '.venv', '__pycache__', '.pytest_cache', 'data_cache',
                'results', 'report', 'output', 'catboost_info'}
    with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            relative = path.relative_to(root)
            if not path.is_file() or excluded.intersection(relative.parts) or path.name == '.DS_Store':
                continue
            archive.write(path, str(Path(root.name) / relative))
    print(output)
