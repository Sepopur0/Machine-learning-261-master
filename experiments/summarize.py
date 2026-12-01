"""Generate actual-result tables, learning curves and a Vietnamese report for B."""
import argparse
import html
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, t as student_t
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def display_name(name):
    if name.startswith('ensemble_weighted__'):
        return 'Ensemble (validation weights)'
    if name.startswith('ensemble_mean__'):
        return 'Ensemble (equal weights)'
    return {'xgboost': 'XGBoost', 'lightgbm': 'LightGBM', 'catboost': 'CatBoost',
            'mlp': 'MLP', 'resnet': 'ResNet', 'ft_transformer': 'FT-Transformer',
            'mlp_ple': 'MLP + PLE', 'tabpfn': 'TabPFN v2',
            'tabpfn_bagging': 'TabPFN v2 bagging'}.get(name, name)


def holm(pvalues):
    pvalues = np.asarray(pvalues, float)
    order = np.argsort(pvalues)
    result = np.empty(len(order))
    running = 0.
    for rank, idx in enumerate(order):
        running = max(running, (len(order)-rank) * pvalues[idx])
        result[idx] = min(1., running)
    return result


def comparisons(frame, metric, root, planned_only=True):
    """Exploratory paired comparisons; corrected t interval accounts for train overlap."""
    rows = []
    scores = frame[(frame.metric == metric) & (frame.train_size == 'full')]
    table = scores.pivot(index='run_id', columns='model', values='value')
    records = [json.loads(p.read_text()) for p in (root / 'records').glob('*.json')]
    ratios = {r['run_id']: r['n_test']/(r['n_fit']+r['n_val']) for r in records}
    for a, b in itertools.combinations(table.columns, 2):
        paired = table[[a, b]].dropna()
        if len(paired) < 10:
            continue
        d = (paired[a] - paired[b]).to_numpy()
        p = 1. if np.all(d == 0) else float(wilcoxon(d, alternative='two-sided').pvalue)
        n = len(d)
        ratio = np.mean([ratios[i] for i in paired.index])
        se = np.sqrt((1/n + ratio) * np.var(d, ddof=1))
        mean = float(np.mean(d))
        if se == 0:
            tp = 1. if mean == 0 else 0.
        else:
            tp = float(2 * student_t.sf(abs(mean/se), df=n-1))
        width = float(student_t.ppf(.975, df=n-1)*se)
        rows.append(dict(model_a=a, model_b=b, n_pairs=n, mean_a_minus_b=mean,
                         wilcoxon_p=p, corrected_t_p=tp, corrected_ci_low=mean-width,
                         corrected_ci_high=mean+width))
    cfg = json.loads((root / 'manifest.json').read_text())['config']
    if planned_only and cfg['dataset'] == 'house_sales':
        planned = {frozenset(pair) for pair in [
            ('mlp', 'ft_transformer'), ('mlp', 'mlp_ple'),
            ('tabpfn', 'tabpfn_bagging'), ('catboost', 'ft_transformer'),
            ('catboost', 'tabpfn'), ('catboost', 'lightgbm'), ('catboost', 'xgboost')]}
        planned.update(frozenset(('catboost', name)) for name in table.columns if name.startswith('ensemble_'))
        rows = [r for r in rows if frozenset((r['model_a'], r['model_b'])) in planned]
    if rows:
        adjusted = holm([r['wilcoxon_p'] for r in rows])
        adjusted_t = holm([r['corrected_t_p'] for r in rows])
        for r, p, tp in zip(rows, adjusted, adjusted_t):
            r['wilcoxon_p_holm'] = float(p)
            r['corrected_t_p_holm'] = float(tp)
    return pd.DataFrame(rows)


def summarize(root, destination=None):
    root = Path(root)
    cfg = json.loads((root / 'manifest.json').read_text())['config']
    out = Path(destination) if destination else root / 'summary'
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(root / 'results.csv')
    requested = {int(n) for n in cfg['train_sizes'] if n is not None}
    df['train_size'] = df.n_train.map(lambda n: str(int(n)) if n in requested else 'full')
    summary = df.groupby(['dataset', 'model', 'train_size', 'metric'], sort=False).agg(
        mean=('value', 'mean'), std=('value', 'std'), n_runs=('run_id', 'nunique'),
        n_train_mean=('n_train', 'mean')).reset_index()
    summary.to_csv(out / 'metrics_summary.csv', index=False)
    unique_runs = df.drop_duplicates(['model', 'run_id', 'n_train'])
    times = unique_runs.groupby(['model', 'train_size']).agg(
        train_seconds_mean=('train_time', 'mean'), infer_seconds_mean=('infer_time', 'mean'),
        n_runs=('run_id', 'nunique')).reset_index()
    times.to_csv(out / 'timing_summary.csv', index=False)
    metric = 'rmse' if cfg['dataset'] == 'house_sales' else ('macro_f1' if cfg['dataset'] == 'students' else 'roc_auc')
    stats = comparisons(df, metric, root)
    stats.to_csv(out / 'paired_comparisons.csv', index=False)
    all_pairs = comparisons(df, metric, root, planned_only=False)
    all_pairs.to_csv(out / 'all_pairs_exploratory.csv', index=False)
    comparison_plan = dict(
        purpose='Method contrasts from the approved scope; exploratory, not preregistered before data collection',
        family_size=len(stats),
        pairs=[] if stats.empty else stats[['model_a', 'model_b']].to_dict(orient='records'),
        all_pairs_family_size=len(all_pairs),
        adjustment='Holm applied separately to the planned family and to the all-pairs diagnostic family')
    (out / 'comparison_plan.json').write_text(json.dumps(comparison_plan, indent=2))
    expected_runs = cfg['n_splits']*cfg['n_repeats']
    coverage = []
    for m in cfg['models']:
        for size in cfg.get('train_sizes_by_model', {}).get(m, cfg['train_sizes']):
            label = 'full' if size is None else str(size)
            count = int(unique_runs[(unique_runs.model == m) & (unique_runs.train_size == label)].run_id.nunique())
            coverage.append(dict(model=m, train_size=label, completed=count, expected=expected_runs))
    coverage_frame = pd.DataFrame(coverage)
    coverage_frame.to_csv(out / 'coverage.csv', index=False)
    complete = all(r['completed'] == r['expected'] for r in coverage)
    primary = summary[summary.metric == metric]
    metric_label = 'RMSE (log price)' if cfg['dataset'] == 'house_sales' else metric
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    if len(cfg['train_sizes']) > 1:
        fig, ax = plt.subplots(figsize=(10, 6))
        for name, group in primary.groupby('model'):
            if name.startswith('ensemble_'):
                continue
            group = group.sort_values('n_train_mean')
            label = f'{display_name(name)} (fit cap {cfg["tabpfn_max_train"]})' if name.startswith('tabpfn') else display_name(name)
            ax.errorbar(group.n_train_mean, group['mean'], yerr=group['std'].fillna(0),
                        marker='o', capsize=3, label=label)
        ax.set(xscale='log', xlabel='Training pool size (includes validation)', ylabel=metric_label,
               title=f'{cfg["dataset"]}: learning curves (mean ± sample SD)')
        ticks = sorted(n for n in cfg['train_sizes'] if n is not None)
        labels = [f'{n/1000:g}k' for n in ticks]
        full_points = primary[primary.train_size == 'full']
        if len(full_points):
            full_tick = float(full_points.n_train_mean.max())
            ticks.append(full_tick)
            labels.append(f'full ({full_tick/1000:.1f}k)')
        ax.set_xticks(ticks, labels)
        ax.grid(alpha=.2)
        ax.legend(fontsize=9, ncol=2)
        fig.tight_layout()
        fig.savefig(out / 'learning_curve.png', dpi=180)
        plt.close(fig)
    full = primary[primary.train_size == 'full'].sort_values('mean', ascending=metric == 'rmse')
    fig, ax = plt.subplots(figsize=(10, max(4, len(full)*.35)))
    names = [display_name(n) for n in full.model]
    ax.barh(names, full['mean'], xerr=full['std'].fillna(0), capsize=3, color='#345d7e')
    ax.invert_yaxis()
    ax.set(xlabel=metric_label, title=f'{cfg["dataset"]}: full training pool, mean ± sample SD')
    fig.tight_layout()
    fig.savefig(out / 'full_comparison.png', dpi=180)
    plt.close(fig)
    rows = []
    for r in full.itertuples():
        rows.append(dict(model=r.model, mean=r.mean, std=r.std, n_runs=r.n_runs))
    status = 'ĐÃ ĐỦ CÁC LƯỢT TRONG CẤU HÌNH' if complete else 'KẾT QUẢ CHƯA ĐỦ CẤU HÌNH'
    paragraphs = [
        f'Báo cáo phần B — {cfg["dataset"]}', status,
        f'Dữ liệu: OpenML {44051 if cfg["dataset"] == "house_sales" else 46918 if cfg["dataset"] == "credit_g" else 46960}. '
        f'Giao thức: {cfg["n_splits"]}-fold × {cfg["n_repeats"]} lần lặp, seed gốc {cfg["seed"]}; '
        f'validation {cfg["val_fraction"]:.0%} của train ngoài. Mọi mô hình dùng chung split.',
        f'Tuning: {cfg["n_trials"]} trial Optuna RandomSampler/mô hình; mode={cfg["tuning_mode"]}. '
        f'DL tối đa {cfg["max_epochs"]} epoch, batch {cfg["batch_size"]}, patience {cfg["patience"]}; '
        f'GBDT tối đa {cfg["n_estimators"]} cây. TabPFN không tuning nếu được chạy.',
        'Mục tiêu tuning là RMSE validation cho hồi quy và log-loss validation cho phân loại. '
        'Đây là lựa chọn siêu tham số; các metric test chỉ được tính sau bước fit cuối của từng cấu hình.',
        f'Thiết bị mặc định: {cfg["device"]}; ngoại lệ theo mô hình: {cfg.get("device_overrides", {})}. '
        'Thời gian được đo trên cùng máy, với thiết bị đã ghi trong cấu hình; không phải so sánh CPU thuần cho mọi mô hình.',
        'Chương 3 — Kết quả House' if cfg['dataset'] == 'house_sales' else f'Kết quả trên {cfg["dataset"]}',
    ]
    audit_path = root.parent.parent / 'data_audit' / f'{cfg["dataset"]}.json'
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        manifest_fingerprint = json.loads((root / 'manifest.json').read_text())['fingerprint']
        if audit['fingerprint'] == manifest_fingerprint:
            paragraphs.append(f'Dataset kiểm tra thực tế có {audit["n_samples"]:,} mẫu, '
                f'{audit["n_features"]} feature ({len(audit["numerical"])} số, '
                f'{len(audit["categorical"])} categorical), {audit["missing_cells"]} ô feature thiếu. '
                'Các con số này lấy từ dữ liệu đã tải, khớp fingerprint của thực nghiệm.')
    if cfg['dataset'] == 'house_sales':
        paragraphs += [
            'Target của bản OpenML 44051 đã là log giá. Không lấy log lần nữa. Metric rmse là RMSE trên log giá. '
            'rmse_raw/mae_raw/r2_raw tính sau exp; mae_log/r2_log ở thang log. Không hiệu chỉnh bias khi exp.',
            'n_train gồm phần fit và validation, tương thích CSV của A. Các fold có thể lệch một dòng; '
            'bảng tổng hợp gộp chúng theo mức full. Mức nhỏ dùng tập con lồng nhau của train và validation, '
            'tách biệt với test. Siêu tham số tái dùng từ mức full; learning curve vì vậy đánh giá cấu hình đã chọn trên full.',
        ]
    elif cfg['dataset'] == 'credit_g':
        paragraphs.append('Nhãn good=0 và bad=1; F1 và ROC-AUC dùng bad làm lớp dương. '
            'Benchmark này không sử dụng cost matrix của dataset gốc. Không diễn giải accuracy hoặc F1 '
            'như chi phí quyết định tín dụng trong ứng dụng thực tế.')
    for row in rows:
        sd = 'chưa đủ mẫu tính std' if not np.isfinite(row['std']) else f'{row["std"]:.5f}'
        paragraphs.append(f'{row["model"]}: {metric} = {row["mean"]:.5f} ± {sd}; {row["n_runs"]} lượt.')
    if len(full):
        best = full.iloc[0]
        paragraphs.append(f'Trong các kết quả hiện có, {best.model} có {metric} trung bình tốt nhất '
                          f'({best["mean"]:.5f}). Đây là mô tả điểm số; cần đọc kiểm định trước khi kết luận khác biệt.')
    if cfg['dataset'] == 'house_sales':
        tree_names = {'xgboost', 'lightgbm', 'catboost'}
        dl_names = {'mlp', 'resnet', 'ft_transformer'}
        trees = full[full.model.isin(tree_names)]
        networks = full[full.model.isin(dl_names)]
        if len(trees) and len(networks):
            tree, network = trees.iloc[0], networks.iloc[0]
            paragraphs.append(f'Trong nhóm GBDT, {tree.model} đạt RMSE log trung bình thấp nhất '
                f'({tree["mean"]:.5f}); trong ba mạng DL cơ sở, {network.model} thấp nhất '
                f'({network["mean"]:.5f}). Hiệu số DL − GBDT là {network["mean"]-tree["mean"]:+.5f}. '
                'So sánh này chỉ mô tả House và cấu hình đang chạy, chưa chứng minh ưu thế trên dữ liệu bảng nói chung.')
        if len(cfg['train_sizes']) > 1:
            paragraphs.append('Ảnh hưởng của kích thước dữ liệu')
            for name, group in primary.groupby('model'):
                if name.startswith('ensemble_'):
                    continue
                group = group.sort_values('n_train_mean')
                if len(group) > 1:
                    small, large = group.iloc[0], group.iloc[-1]
                    change = 100*(small['mean']-large['mean'])/small['mean']
                    paragraphs.append(f'{name}: RMSE log từ {small["mean"]:.5f} ở mức '
                        f'{small.n_train_mean:.0f} dòng thành {large["mean"]:.5f} ở mức '
                        f'{large.n_train_mean:.0f} dòng; mức giảm tương đối {change:+.1f}%. '
                        'Giá trị dương là giảm lỗi; các mức giữa và độ lệch chuẩn thể hiện trên learning curve.')
        paragraphs += ['Chương 4 — Cải tiến',
            'Numerical embedding: mlp_ple dùng các ngưỡng quantile chỉ fit trên train, mã hóa piecewise linear '
            'và projection học được theo từng feature. Cấu hình này được tuning với cùng số trial như MLP thường.']
        paragraphs.append('Với hai ngưỡng liên tiếp q_b và q_(b+1), thành phần mã hóa là '
            'clip((x − q_b)/(q_(b+1) − q_b), 0, 1). Các thành phần được chiếu qua trọng số học được '
            'riêng cho từng feature rồi nối với categorical embedding trước MLP. Số bin tìm trong {8,16,32}, '
            'chiều embedding số trong {4,8}; khoảng ngưỡng trùng nhau được chặn bằng epsilon để tránh chia cho 0. '
            'Đây là biến thể cài đặt của nhóm, không tuyên bố tái lập nguyên xi mọi cấu hình của bài tham khảo.')
        paragraphs.append('MLP thường và MLP+PLE được tuning riêng với ngân sách bằng nhau. Vì vậy kết quả so sánh '
            'hai biến thể sau tuning, chưa cô lập tuyệt đối ảnh hưởng của embedding khi giữ cố định mọi siêu tham số backbone.')
        if {'mlp', 'mlp_ple'}.issubset(set(full.model)):
            ordinary = float(full.loc[full.model == 'mlp', 'mean'].iloc[0])
            embedded = float(full.loc[full.model == 'mlp_ple', 'mean'].iloc[0])
            paragraphs.append(f'Embedding thay đổi RMSE log trung bình từ {ordinary:.5f} thành {embedded:.5f}; '
                              f'chênh lệch embedding − MLP = {embedded-ordinary:+.5f}. Giá trị âm là cải thiện.')
        if any(n.startswith('ensemble_') for n in full.model):
            paragraphs.append('Ensemble kết hợp các thành viên được khai báo trong params. Bản mean dùng trọng số bằng nhau; '
                'bản weighted tối thiểu hóa MSE validation với trọng số không âm, tổng bằng 1. Test chỉ để đánh giá. '
                'Dự đoán được gộp trên thang log giá trước khi exp để tính metric thang gốc. '
                'Chi phí ensemble là tổng chi phí thành viên cộng bước kết hợp; thời gian tuning của thành viên được báo riêng.')
            for row in full[full.model.str.startswith('ensemble_')].itertuples():
                baseline = full[(~full.model.str.startswith('ensemble_')) & (full.model != 'tabpfn_bagging')].iloc[0]
                paragraphs.append(f'{row.model}: RMSE log trung bình {row.mean:.5f}, '
                    f'chênh lệch so với mô hình đơn có điểm trung bình tốt nhất ({baseline.model}) '
                    f'là {row.mean-baseline["mean"]:+.5f}. Đây là so sánh mô tả sau đánh giá; '
                    'không dùng việc chọn mô hình đơn tốt nhất trên test để học trọng số ensemble.')
        if any(n.startswith('tabpfn') for n in full.model):
            paragraphs.append(f'TabPFN v2 dùng tối đa {cfg["tabpfn_max_train"]} dòng fit mỗi thành viên; '
                f'bagging dùng {cfg["n_bags"]} tập con ngẫu nhiên không hoàn lại trong mỗi tập, có thể chồng lặp giữa các tập. '
                'Trục learning curve là n_train danh nghĩa trước giới hạn TabPFN, không phải số dòng fit thực tế của TabPFN. '
                'Bagging chỉ chạy ở các mức ghi trong train_sizes_by_model của manifest.')
            paragraphs.append('TabPFN sử dụng checkpoint tiền huấn luyện, nên fit chủ yếu chuẩn bị context và tiền xử lý; '
                              'phần suy luận có thể chiếm phần lớn thời gian. Không tính chi phí tiền huấn luyện checkpoint '
                              'vào train_time của thực nghiệm này; đây là khác biệt với các mô hình học từ đầu.')
        if {'tabpfn', 'tabpfn_bagging'}.issubset(set(full.model)):
            single = float(full.loc[full.model == 'tabpfn', 'mean'].iloc[0])
            bag = float(full.loc[full.model == 'tabpfn_bagging', 'mean'].iloc[0])
            paragraphs.append(f'Bagging thay đổi RMSE log trung bình của TabPFN từ {single:.5f} '
                              f'thành {bag:.5f}, hiệu số {bag-single:+.5f}. '
                              'Đọc thêm bảng thời gian để đánh giá lợi ích so với chi phí nhiều lần suy luận.')
    if not stats.empty:
        paragraphs.append('Kiểm định và mức độ khác biệt')
        paragraphs.append(f'Bảng kiểm định chính gồm {len(stats)} cặp theo các câu hỏi phương pháp của thí nghiệm. '
            'Holm áp dụng trong nhóm cặp này. '
            'Các cặp được xác định theo phạm vi phương pháp, không lọc theo p-value; đây là phân tích thăm dò, '
            'không phải kế hoạch đăng ký trước khi thu thập dữ liệu. Bảng all_pairs_exploratory giữ mọi cặp '
            'và hiệu chỉnh Holm riêng trên toàn bộ nhóm cặp để đối chiếu.')
        key_pairs = [('mlp', 'mlp_ple'), ('mlp', 'ft_transformer'), ('tabpfn', 'tabpfn_bagging')]
        for a, b in key_pairs:
            selected = stats[((stats.model_a == a) & (stats.model_b == b)) |
                             ((stats.model_a == b) & (stats.model_b == a))]
            if len(selected):
                r = selected.iloc[0]
                paragraphs.append(f'{r.model_a} so với {r.model_b}: hiệu số RMSE trung bình '
                    f'{r.mean_a_minus_b:+.5f}, CI 95% có hiệu chỉnh '
                    f'[{r.corrected_ci_low:+.5f}, {r.corrected_ci_high:+.5f}], '
                    f'Wilcoxon p sau Holm={r.wilcoxon_p_holm:.5g}, '
                    f'corrected t-test p sau Holm={r.corrected_t_p_holm:.5g}, {r.n_pairs} cặp. '
                    'Các kiểm định này mang tính thăm dò khi dùng first_split.')
        mixed = stats[(stats.wilcoxon_p_holm < .05) & (stats.corrected_t_p_holm >= .05)]
        if len(mixed):
            paragraphs.append(f'Có {len(mixed)} cặp đạt p < 0,05 theo Wilcoxon + Holm nhưng không đạt '
                'theo corrected t-test + Holm. Hai cách kiểm định chưa nhất quán ở các cặp này; '
                'không kết luận ưu thế chắc chắn chỉ dựa trên một kết quả kiểm định thuận lợi.')
    paragraphs += ['Hạn chế và cách diễn giải',
        'Nếu tuning_mode=first_split, siêu tham số chọn trên split đầu có thể chịu ảnh hưởng từ các mẫu trở thành test '
        'ở split sau. Kết quả và p-value chỉ nên xem là thăm dò; việc dùng cùng giao thức không loại bỏ rủi ro này. '
        'Để kiểm tra chặt chẽ, chạy lại với per_split trong thư mục output riêng.',
        'Các fold dùng chung dữ liệu nên không độc lập. Bảng paired_comparisons có Wilcoxon + Holm và corrected '
        'resampled t-test, khoảng tin cậy hiệu số có hiệu chỉnh phần train chồng lặp. Đây vẫn là xấp xỉ. '
        'Khoảng tin cậy 95% là cho từng cặp, không phải khoảng tin cậy đồng thời sau hiệu chỉnh nhiều so sánh. '
        'Chỉ xuất kiểm định khi có ít nhất 10 cặp; mean_a_minus_b âm là A tốt hơn B đối với RMSE. '
        'Không kết luận tổng quát về DL so với GBDT từ riêng House.',
        'Dataset có một cặp dòng feature trùng nhau, giữ nguyên bản benchmark. Chưa có ID bất động sản để '
        'thực hiện group split; nếu cùng căn nhà xuất hiện nhiều lần, đánh giá ngẫu nhiên có thể lạc quan.',
        'Nguồn: OpenML; mã nguồn mô hình DL do A bàn giao; GBDT dùng XGBoost, LightGBM, CatBoost. '
        'Tham khảo phương pháp: Gorishniy et al. (2021), Revisiting Deep Learning Models for Tabular Data; '
        'Gorishniy et al. (2022), On Embeddings for Numerical Features in Tabular Deep Learning, arXiv:2203.05556; '
        'Nadeau và Bengio (2003), Inference for the Generalization Error.']
    references = [
        (f'OpenML dataset {cfg["dataset"]}', f'https://www.openml.org/d/{44051 if cfg["dataset"] == "house_sales" else 46918 if cfg["dataset"] == "credit_g" else 46960}'),
        ('Grinsztajn, Oyallon và Varoquaux (2022). Why do tree-based models still outperform deep learning on tabular data?',
         'https://arxiv.org/abs/2207.08815'),
        ('Gorishniy et al. (2022). On Embeddings for Numerical Features in Tabular Deep Learning',
         'https://arxiv.org/abs/2203.05556'),
        ('scikit-learn. Statistical comparison of models using grid search; công thức Nadeau và Bengio',
         'https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html'),
        ('Prior Labs. TabPFN source and checkpoint documentation', 'https://github.com/PriorLabs/TabPFN')]
    if cfg['dataset'] == 'credit_g':
        references.insert(1, ('Hofmann (1994). Statlog (German Credit Data). UCI', 'https://doi.org/10.24432/C5NC77'))
    reference_text = '\n'.join(f'{title}: {url}' for title, url in references)
    (out / 'report_vi.txt').write_text('\n\n'.join(paragraphs) + '\n\nTài liệu tham khảo\n' + reference_text, encoding='utf-8')
    heading_prefixes = ('Chương ', 'Hạn chế và ', 'Ảnh hưởng của ', 'Kiểm định và ')
    body = ''.join(f'<h2>{html.escape(p)}</h2>' if p.startswith(heading_prefixes)
                   else f'<p>{html.escape(p)}</p>' for p in paragraphs)
    images = '<img src="full_comparison.png" alt="Model comparison">'
    if (out / 'learning_curve.png').exists():
        images += '<img src="learning_curve.png" alt="Learning curves">'
    table_html = full[['model', 'mean', 'std', 'n_runs']].to_html(index=False, float_format=lambda v: f'{v:.6f}')
    document = '<!doctype html><html lang="vi"><meta charset="utf-8"><title>Phần B — Kết quả thực nghiệm</title>'
    document += '<style>body{font:16px/1.65 system-ui;max-width:1100px;margin:48px auto;padding:0 24px;color:#17212b}'
    document += 'img{max-width:100%}table{border-collapse:collapse;font-size:13px}td,th{padding:6px 10px;border:1px solid #ddd}'
    document += 'th{background:#edf1f5}.scroll{overflow:auto}</style><h1>Phần B — Kết quả thực nghiệm</h1>'
    document += body + images + '<h2>Bảng kết quả full</h2><div class="scroll">' + table_html + '</div>'
    document += '<h2>Thời gian ở mức full</h2><div class="scroll">' + times[times.train_size == 'full'].to_html(index=False) + '</div>'
    document += '<details><summary>Kết quả chi tiết mọi mức dữ liệu</summary><div class="scroll">'
    document += summary.to_html(index=False, float_format=lambda v: f'{v:.6f}') + '</div></details>'
    document += '<h2>Tài liệu tham khảo</h2><ul>' + ''.join(
        f'<li><a href="{html.escape(url, quote=True)}">{html.escape(title)}</a></li>' for title, url in references) + '</ul></html>'
    (out / 'report.html').write_text(document, encoding='utf-8')
    (out / 'status.json').write_text(json.dumps(dict(complete=complete, coverage=coverage, config=cfg), indent=2))
    print(f'{status}: {out}', flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    summarize(a.root, a.out)
