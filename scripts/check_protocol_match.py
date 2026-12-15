"""Kiểm tra cấu hình DL (phần A) khớp giao thức của GBDT (phần B) trước khi chạy.

    python scripts/check_protocol_match.py configs/credit_g_gpu.json configs/credit_g_dl.json

Các khóa dưới đây phải giống hệt nhau để so sánh công bằng và ghép cặp theo run_id.
Khóa không so sánh: models, out, device, threads, train_sizes, n_estimators (chỉ dùng cho GBDT).
"""
import json
import sys
from pathlib import Path

PROTOCOL_KEYS = ['dataset', 'n_trials', 'n_splits', 'n_repeats', 'seed', 'val_fraction',
                 'tuning_mode', 'split_dir', 'max_epochs', 'patience', 'batch_size',
                 'house_source_scale']


def main(a, b):
    ca, cb = json.loads(Path(a).read_text()), json.loads(Path(b).read_text())
    bad = [(k, ca.get(k), cb.get(k)) for k in PROTOCOL_KEYS if ca.get(k) != cb.get(k)]
    for k, va, vb in bad:
        print(f'KHÁC  {k}: {a}={va!r}  {b}={vb!r}')
    if ca['out'] == cb['out']:
        print('LỖI   hai cấu hình dùng cùng thư mục out (manifest sẽ xung đột)')
        bad.append(('out', ca['out'], cb['out']))
    if not bad:
        print('OK: giao thức khớp trên', ', '.join(PROTOCOL_KEYS))
    return 1 if bad else 0


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
