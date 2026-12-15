# Thực nghiệm dữ liệu bảng — phần A và B

## Notebook Colab

Dùng GPU (T4 trở lên). Notebook clone repo vào `/content/drive/MyDrive/ml261/`: A và C dùng chung `Machine-learning-261-master`, B dùng `...-B`, notebook chung dùng `...-ALL`. Không chạy đồng thời hai notebook trên cùng một bản clone. Tất cả có thể chạy lại: lần chạy trước còn dang dở thì tự tiếp tục (`[resume]`).

| Notebook | Làm gì | Ghi kết quả vào | Ghi báo cáo vào |
|---|---|---|---|
| `notebooks/part_b_colab.ipynb` | B: GBDT credit-g, House (learning curve, ensemble, review) | `results/part_b/` | `report/part_b/house/` |
| `notebooks/part_a_colab.ipynb` | A: MLP/ResNet/FT-T và TabPFN trên credit-g; cần `results/part_b/credit_g` (chạy B trước) cho mục 9 Aggregate và 10 Learning curve | `results/part_a/credit_g/` | `report/part_a/credit_g/` (`aggregate_full_roc_auc.*`, `learning_curve_roc_auc.*`) |
| `notebooks/part_c_colab.ipynb` | C: Students (GBDT, DL, TabPFN, 4 biến thể), thống kê, SHAP; mục thống kê dùng kết quả A và B nếu đã có | `results/part_c/` | `report/part_c/` |
| `notebooks/all_colab.ipynb` | Chạy cả A, B, C từ đầu đến cuối trong một phiên, rồi thống kê và báo cáo | `results/all/` | `report/all/` |

### `all_colab.ipynb`

- Không cần chạy ba notebook kia trước. Notebook sao chép các config trong `configs/` sang `configs/all/` và chỉ đổi `out` thành `results/all/<tên>`, nên không đụng vào `results/part_*`. Bộ chia dữ liệu `splits/` dùng chung nên giao thức giống hệt lúc chạy riêng.
- Thứ tự: kiểm tra giao thức A/B, hồ sơ dataset, B (credit-g GBDT, House, ensemble), A (DL, TabPFN), C (Students chính, 4 biến thể), rồi báo cáo.
- Báo cáo trong `report/all/`: `dataset_profile/` (bảng thuộc tính), `main/` (mean ± std, kiểm định cặp Wilcoxon và corrected t có hiệu chỉnh Holm, hạng trung bình, learning curve, khoảng cách DL so với GBDT theo kích thước), `gap_vs_size.png`, `tabpfn_vs_gbdt.csv`, `variants_*/` và `variants_all.csv` (tính không đồng nhất của đặc trưng), `timing.csv`, `house_b/` (ensemble, TabPFN bagging, bảng so sánh định sẵn), `credit_g/` (gộp A và B), `explain/` (SHAP).
- Thời gian tính toán ước lượng khoảng 2 giờ trên T4 (không kể tải dữ liệu và trọng số TabPFN). Lỗi ở bất kỳ bước nào làm notebook dừng ngay; chạy lại từ đầu sẽ bỏ qua phần đã xong.
- Cả ba dataset đều có learning curve cho DL và GBDT. `configs/credit_g_gpu.json` chạy các mức 100/200/500/full giống `credit_g_dl.json`. Nếu `results/part_b/credit_g` đã chạy bản cũ (chỉ full) thì xoá thư mục đó rồi chạy lại B (khoảng vài phút), vì manifest sẽ báo "Manifest changed".

### Thiết bị

Các config đều dùng `"device": "cuda"`. XGBoost và CatBoost chạy trên GPU; LightGBM luôn chạy CPU (bản pip không có CUDA). Optuna, tiền xử lý, SHAP và kiểm định thống kê chạy CPU.

## Phần B — GBDT và House Sales

**Người làm phần C đọc trước:** [Ghi chú bàn giao B → C](HANDOFF_B_TO_C.md).

Phân công chính thức theo ảnh nhóm đã chốt: B làm GBDT + Optuna, chạy House bằng GBDT/DL,
learning curve, numerical embedding, ensemble/bagging, viết kết quả House và chương cải tiến.

### Kết quả đã hoàn thành và kiểm tra

- Credit-g: 45 lượt GBDT, 20 trial/mô hình.
- House: 410 lượt mô hình + 100 kết quả ensemble; 10 lượt ở mỗi mức được cấu hình.
- 22 test code qua; metric/split đã kiểm tra từ dự đoán; resume giữ nguyên SHA-256 CSV.

Xem [review từng bước](report/part_b/plan_review.txt),
[báo cáo House có bảng và biểu đồ](report/part_b/house/report.html),
[nội dung kết quả và chương cải tiến](report/part_b/house/report_vi.txt),
[CSV House cho C](results/part_b/house_final/results.csv) và
[CSV credit-g](results/part_b/credit_g/results.csv).

Ensemble trọng số có RMSE log trung bình thấp nhất (0,16540); LightGBM là mô hình đơn
có điểm thấp nhất (0,16624). Đây là mô tả điểm số, không kết luận ý nghĩa thống kê từ
xếp hạng. Giới hạn first_split, tính phụ thuộc giữa các fold và cap TabPFN 1.000 mẫu
được ghi rõ trong báo cáo.

### Môi trường

Python 3.12 được dùng để kiểm tra. Chạy lệnh từ thư mục gốc repo:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-b.txt
# Khi cần TabPFN và bagging:
.venv/bin/python -m pip install -r requirements-b-tabpfn.txt
```

Trên macOS, dùng `sh scripts/python_b.sh` thay cho `.venv/bin/python` để XGBoost/LightGBM
tìm thấy OpenMP đã đi kèm PyTorch. Script cũng đặt các cache trong repo.
`requirements-b-lock-macos.txt` ghi chính xác các phiên bản của lần chạy local; dùng file này
cho macOS Apple Silicon. Linux/Colab dùng các requirements thông thường.

### Kiểm tra và dữ liệu

```bash
sh scripts/python_b.sh -m pytest tests/test_part_b.py -q
sh scripts/python_b.sh tests/smoke_test.py
sh scripts/python_b.sh scripts/audit_data.py
```

Dữ liệu công khai tải từ OpenML: credit-g 46918 và House Sales 44051. Lần sau đọc lại cache
Parquet/NumPy trong `data_cache/part_b/` nên chạy được offline. Không commit cache hoặc trọng số.
Kết quả kiểm tra dữ liệu nằm ở `results/data_audit/`.

**House 44051 đã có target log giá** (khoảng 11,23–15,86 ở bản đã tải). B mặc định
`--house-source-scale log`; chỉ chọn `raw` nếu tự thay nguồn bằng giá gốc. Không log hai lần.

### Chạy thực nghiệm

Chạy thử GBDT trước:

```bash
sh scripts/python_b.sh scripts/run_gbdt.py --dataset credit_g \
  --out results/part_b/credit_pilot --n-trials 2 --n-repeats 3 \
  --n-estimators 100 --max-runs 1
```

Các cấu hình tái lập lần chạy chính:

```bash
sh scripts/python_b.sh scripts/run_gbdt.py --config configs/credit_g_gpu.json
PART_B_TUNING_WORKERS=3 sh scripts/python_b.sh scripts/run_learning_curve.py \
  --config configs/house_gpu.json
sh scripts/python_b.sh scripts/run_learning_curve.py --config configs/house_tabpfn_gpu.json
```

Cấu hình cuối (chạy trên GPU NVIDIA, ví dụ T4 trên Colab):

```bash
sh scripts/python_b.sh scripts/run_learning_curve.py --config configs/house_final.json
```

`house_final.json` đặt `"device": "cuda"` cho mọi mô hình: XGBoost và CatBoost chạy GPU, LightGBM luôn chạy CPU
(bản pip không hỗ trợ CUDA), còn MLP, ResNet, FT-Transformer, MLP+PLE, TabPFN v2 và bagging chạy GPU. Có 8 mô hình/biến thể ở 5 mức dữ liệu × 10 lượt và bagging ở full ×
10 lượt, tổng **410 lượt model-fit**, chưa kể tuning và ensemble. Bagging tập trung ở full
để đánh giá cải tiến, không lặp lại cả learning curve. Giới hạn TabPFN 1.000 mẫu/thành viên
được giữ nguyên để kiểm soát tài nguyên. Kết quả cuối ghi vào `results/part_b/house_final/`.
Cần máy có GPU NVIDIA và PyTorch bản CUDA; không có GPU thì runner báo lỗi thay vì lặng lẽ chạy CPU.
Giữ `PART_B_TUNING_WORKERS=1` khi dùng GPU; nhiều process trên cùng một GPU tranh tài nguyên.

Các kết quả CPU phù hợp đã được chuyển bằng `scripts/import_b_runs.py`, có kiểm tra fingerprint,
split, ngân sách, phiên bản thư viện và thiết bị từng mô hình; nguồn gốc được ghi trong record.
Các thư mục `house_pilot`, `house_mps_pilot`, `house_main`, `house_tabpfn` là pilot hoặc lần chạy
CPU được lưu trước khi chuyển cấu hình, không dùng như bộ kết quả hoàn chỉnh.

`credit_g_gpu.json`: ba GBDT, 15 lượt, 20 trial/mô hình. `house_gpu.json`: XGBoost, LightGBM,
CatBoost, MLP, ResNet, FT-Transformer, MLP+PLE; 10 lượt, 20 trial/mô hình; DL tối đa 50 epoch,
batch 256, early stopping patience 12. Learning curve: 1k, 2k, 5k, 10k và full.

`house_tabpfn_gpu.json`: TabPFN v2 đơn và bagging 3 tập con; tối đa 1.000 mẫu mỗi lần fit
(giới hạn giữ từ lần chạy CPU/MPS để so sánh được). Đây là giới hạn tài nguyên riêng của TabPFN, phải ghi rõ khi so với mô hình
train trên toàn bộ dữ liệu. CPU có thể rất chậm. GPU có thể dùng giới hạn lớn hơn trong
một cấu hình và thư mục output mới. Gói TabPFN và checkpoint là hai phiên bản khác nhau:
gói 10.3.0 nhưng B chọn rõ checkpoint v2, không dùng mặc định thay đổi theo gói.
Checkpoint lưu trong `data_cache/tabpfn/`. Mọi nhu cầu xác thực do người dùng cấu hình qua
biến môi trường; script không mở trình duyệt đăng nhập hoặc lưu token vào repo.

Chọn một phần để tiếp tục, vẫn giữ nguyên manifest:

```bash
sh scripts/python_b.sh scripts/run_house.py --config configs/house_gpu.json \
  --models mlp mlp_ple --max-runs 1
```

Với `--config`, chỉ `--models` và `--max-runs` chọn phạm vi thực thi; các thiết lập khác lấy
từ JSON. Muốn đổi ngân sách, device, seed hoặc dữ liệu: sửa bản sao config, đổi `out`.
Manifest khóa dữ liệu, cấu hình và phiên bản thư viện để tránh trộn kết quả khác giao thức.
Không chạy hai tiến trình ghi vào cùng một output. `PART_B_TUNING_WORKERS` chỉ chạy các trial
độc lập bằng process; không thay đổi bộ siêu tham số đã lấy mẫu. Mặc định là 1 worker.

### Giao thức, chống rò rỉ và thời gian

- Tiền xử lý chỉ fit trên train. XGBoost/LightGBM dùng one-hot; CatBoost dùng categorical gốc.
- Các mô hình dùng chung `splits/<dataset>.json`; metadata kiểm tra fingerprint và cấu hình split.
- `n_train` gồm fit + validation, giống A. CSV có thêm `n_fit`, `n_val`, `tune_time`, `train_size`.
- `full` có thể lệch một dòng giữa các fold; bảng tổng hợp xử lý chung thành mức full.
  Khi C tổng hợp nhiều mức dữ liệu, nhóm theo `train_size` (ví dụ `full`, `1000`) thay vì
  tách các fold full theo số dòng `n_train` chênh nhau một đơn vị.
- Mức dữ liệu nhỏ là các tập con lồng nhau, giữ train/validation/test tách biệt. Tuning trên
  full rồi tái dùng cho learning curve, nên đây không phải tuning riêng cho từng mốc.
- `first_split` là chế độ tương thích A: tuning trên split đầu rồi tái dùng. Train/validation
  của split đầu có thể trở thành test ở split khác; cùng giao thức không xóa được thiên lệch này.
  Muốn đánh giá chặt chẽ, đặt `tuning_mode=per_split` và `out` mới cho tất cả mô hình.
- Optuna dùng RandomSampler với seed cố định riêng cho từng trial, hỗ trợ resume chính xác.
  Study của A vẫn dùng TPE; khi so sánh trên House, tất cả mô hình có tuning đi qua runner B
  và cùng dùng RandomSampler. Không trộn kết quả TPE của A với kết quả này mà không ghi rõ.
- `train_time`: preprocessing + fit, không gồm tuning. `infer_time`: dự đoán test, có preprocessing.
  `tune_time`: tổng thời gian các trial, tái dùng ở các fold/mốc; không cộng cột này trên mọi dòng CSV.
  Khi tuning đồng thời, tổng thời gian trial khác thời gian chờ thực; xem `scheduling` trong `best.json`.
- Kết quả lưu nguyên tử sau mỗi mô hình, mỗi trial. Chạy lại bỏ qua phần có đủ record và dự đoán.
  Chỉ chạy thử ít epoch/trial phải dùng output riêng, không ghi chung vào lần chạy chính.

### Cải tiến và báo cáo

```bash
sh scripts/python_b.sh scripts/run_ensemble.py --root results/part_b/house_final \
  --members catboost ft_transformer mlp_ple
sh scripts/python_b.sh scripts/review_b.py --root results/part_b/house_final --require-complete
sh scripts/python_b.sh scripts/summarize_b.py --root results/part_b/house_final \
  --out report/part_b/house
sh scripts/python_b.sh scripts/summarize_b.py --root results/part_b/credit_g \
  --out report/part_b/credit_g
```

Thành viên ensemble được định trước, không chọn bằng test. Bản `mean` dùng trọng số bằng nhau;
bản `weighted` chọn trọng số không âm, tổng bằng 1 trên validation. Script kiểm tra chỉ số và
nhãn train/validation/test trùng nhau trước khi gộp. Timing ensemble là tổng chi phí mô hình
thành viên cộng bước kết hợp, không phải một phép đo train lại độc lập.
Dự đoán House được gộp trên thang log giá; sau đó mới exp để tính metric thang gốc.

MLP+PLE dùng ngưỡng quantile trên train, mã hóa piecewise linear và projection học được theo
từng feature. So với MLP thường bằng cùng split, cùng số trial. Không sửa module A để thêm biến thể.

Đầu ra mỗi thí nghiệm:

```text
manifest.json          Cấu hình, fingerprint, môi trường
results.csv            CSV chuẩn cho C; giữ đúng các cột chung
records/*.json         Một bản ghi mỗi model × split × mức dữ liệu
predictions/*.npz      Dự đoán validation/test và chỉ số (không commit)
trials/*/best.json     Tham số tốt nhất và thời gian tuning
trials/*/trial_*.json  Trial journal nhỏ, giữ để kiểm tra ngân sách và resume
provenance/*.json      Manifest nguồn của kết quả được nhập tương thích
```

Đầu ra tổng hợp: `metrics_summary.csv`, `timing_summary.csv`, `coverage.csv`,
`paired_comparisons.csv`, biểu đồ PNG, `report_vi.txt` và `report.html`.
`comparison_plan.json` ghi các cặp theo câu hỏi phương pháp và số phép so sánh được hiệu chỉnh;
`all_pairs_exploratory.csv` giữ bảng đủ mọi cặp với Holm riêng để C kiểm tra. Không chọn cặp
dựa trên p-value. Đây là kế hoạch tương phản theo phạm vi công việc, không đăng ký trước dữ liệu.
`coverage.csv`/`status.json` là nơi kiểm tra đã đủ lượt hay chưa; có code không đồng nghĩa đã
có kết quả. Báo cáo chỉ dùng số liệu đang có và ghi rõ nếu chưa đủ cấu hình.

Metric House: `rmse` là RMSE log; `mae_log`, `r2_log` cùng thang; `rmse_raw`, `mae_raw`,
`r2_raw` sau exp. Mean ± sample std qua các lượt. Kiểm định chỉ sinh khi có ít nhất 10 cặp:
Wilcoxon + Holm, corrected resampled t-test + Holm và khoảng tin cậy hiệu số có hiệu chỉnh.
Với first_split, coi kiểm định là thăm dò. Phần kiểm định chính thức toàn nhóm do C phụ trách.

Thư mục `tabgbdt/` chứa mô hình/tuning cây; `experiments/` chứa runner chung, xử lý House,
numerical embedding, bagging, ensemble và tổng hợp. Module `tabdl/` của A được giữ nguyên.
Notebook `notebooks/part_b_colab.ipynb` cho phép tải ZIP source lên Colab, chạy kiểm tra,
thực nghiệm, ensemble và xuất ZIP kết quả. Notebook được cung cấp để chạy trên Colab;
kết quả local được xác nhận riêng bằng các script và `review.json`.
Tạo ZIP source nhẹ bằng `sh scripts/python_b.sh scripts/package_b.py`; file nằm tại
`output/part_b_source.zip`, đã loại môi trường Python, cache dữ liệu/trọng số và kết quả.

Tài liệu API tham khảo: [XGBoost](https://xgboost.readthedocs.io/en/stable/python/python_api.html),
[LightGBM](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html),
[CatBoost](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_fit),
[TabPFN](https://github.com/PriorLabs/TabPFN). Tham khảo phương pháp PLE:
[Gorishniy et al., 2022](https://arxiv.org/abs/2203.05556).

---

## Phần A — DL + TabPFN, dataset credit-g

Bộ code này cài MLP, ResNet, FT-Transformer (PyTorch thuần) và wrapper TabPFN, theo giao diện chung của nhóm.

## Cài đặt

```bash
pip install openml scikit-learn pandas numpy optuna torch tabpfn
```

Chạy trên Colab: bật GPU (Runtime > Change runtime type > T4), rồi dùng `--device cuda`.

## Kiểm tra nhanh (không cần mạng, không cần TabPFN)

```bash
python tests/smoke_test.py
```

## Chạy thực nghiệm credit-g

```bash
# Đủ giao thức: 5-fold x 3 lần lặp = 15 lần chạy, cùng 20 trial tuning cho MLP/ResNet/FT-T
python scripts/run_experiment.py --dataset credit_g \
    --models mlp resnet ft_transformer tabpfn --n-trials 20 --device cuda

# Learning curve mức nhỏ (tái dùng siêu tham số đã tuning)
python scripts/run_experiment.py --dataset credit_g \
    --models mlp resnet ft_transformer tabpfn --n-train 100 200 500 --device cuda
```

Kết quả: `results/credit_g_dl.csv` (định dạng dài), siêu tham số tốt nhất: `results/best_params/`.
Script tự bỏ qua các lần chạy đã có trong CSV, nên chạy lại sau khi phiên Colab bị ngắt sẽ tiếp tục từ chỗ dở.

## Cấu trúc

| File | Nội dung |
|---|---|
| `tabdl/data.py` | Tải dataset OpenML, tạo và lưu split (thuộc phạm vi người C) |
| `tabdl/metrics.py` | Metric theo task (thuộc phạm vi người C) |
| `tabdl/preprocess.py` | Tiền xử lý fit trên train: median, standard/quantile, mã hóa categorical, gộp giá trị hiếm |
| `tabdl/torch_models.py` | Kiến trúc MLP, ResNet, FT-Transformer |
| `tabdl/models.py` | Vòng huấn luyện (AdamW, early stopping), wrapper TabPFN, `get_model` |
| `tabdl/tune.py` | Không gian tìm kiếm và hàm `tune` (Optuna) |
| `scripts/run_experiment.py` | Chạy toàn bộ giao thức trên một dataset |
| `tests/smoke_test.py` | Kiểm tra code trên dữ liệu tổng hợp |

## Quy ước chung với B và C

- `get_model(name, task, cat_cols, params, seed, device)` trả về đối tượng có `fit(X_tr, y_tr, X_val, y_val)`, `predict`, `predict_proba`.
- Cùng số trial `--n-trials` cho mọi mô hình có tuning; TabPFN dùng cấu hình mặc định (ngoại lệ, ghi rõ trong báo cáo).
- Tuning một lần trên split đầu rồi dùng lại cho các lần chạy còn lại (có thể hơi lạc quan cho các split sau; áp dụng đồng nhất cho mọi mô hình).
- CSV kết quả: `dataset, model, run_id, n_train, metric, value, train_time, infer_time, params`. Cột `n_train` là phần mở rộng so với hợp đồng ban đầu; người C cần thêm vào script thống kê (khi so sánh chỉ lấy các dòng cùng `n_train`).
- Cùng file split `splits/<dataset>.json` cho mọi mô hình, để các lần chạy ghép cặp được khi kiểm định thống kê.

## Những điểm cần kiểm tra

1. ID OpenML 46918 đúng là credit-g, số mẫu, số feature, tên các lớp (code đặt "bad" là lớp dương nếu nhãn là good/bad).
2. API của gói `tabpfn` (tên tham số `categorical_features_indices`, `n_estimators`, giới hạn mẫu, VRAM) có thể khác giữa v2 và 2.5; wrapper chưa được chạy thử vì cần tải trọng số.
3. Không gian tìm kiếm trong `tune.py` là thu nhỏ từ Gorishniy et al. (2021); đối chiếu lại với bài gốc.
4. Kiến trúc là bản đơn giản hóa; nếu muốn dùng bản tham chiếu, thay bằng `rtdl_revisiting_models` hoặc PyTorch Tabular.
5. `tests/smoke_test.py` đã chạy thành công (PyTorch 2.15, Optuna 5.0, CPU) trên dữ liệu tổng hợp cho cả 3 loại task. Chưa chạy trên dữ liệu thật credit-g (môi trường soạn code không truy cập được OpenML) và chưa chạy TabPFN (cần tải trọng số); cần chạy thử trên máy hoặc Colab của nhóm.
