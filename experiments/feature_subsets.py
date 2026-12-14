"""Chọn tập đặc trưng cho thí nghiệm tính không đồng nhất (S2) và nhóm thời gian (S4).

Hàm chỉ tạo Dataset mới (không sửa dữ liệu gốc). Phải gọi SAU khi đã tính fingerprint và
tạo split trên dữ liệu đầy đủ, để mọi biến thể dùng chung đúng một bộ split.
"""
from dataclasses import replace


def select_features(ds, feature_set='all', drop_prefixes=()):
    if feature_set not in ('all', 'numeric', 'categorical'):
        raise ValueError("feature_set phải là 'all', 'numeric' hoặc 'categorical'")
    cols = list(ds.X.columns)
    norm = lambda s: str(s).lower().replace(' ', '_')      # không phân biệt hoa/thường, khoảng trắng = gạch dưới
    for prefix in drop_prefixes:
        hit = [c for c in cols if norm(c).startswith(norm(prefix))]
        if not hit:
            raise ValueError(f'drop_feature_prefixes: không cột nào bắt đầu bằng {prefix!r}. '
                             f'Các cột hiện có: {list(ds.X.columns)}')
        cols = [c for c in cols if c not in hit]
    cat = set(ds.cat_cols)
    if feature_set == 'numeric':
        cols = [c for c in cols if c not in cat]
    elif feature_set == 'categorical':
        cols = [c for c in cols if c in cat]
    if not cols:
        raise ValueError('Không còn đặc trưng nào sau khi lọc')
    if cols == list(ds.X.columns):
        return ds
    X = ds.X[cols].reset_index(drop=True)
    return replace(ds, X=X, cat_cols=[c for c in ds.cat_cols if c in cols])
