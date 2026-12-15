# Bàn giao phần B cho phần C

Ghi chú ngày 07/12/2026, đối chiếu source và kết quả đang có trong repo. Phân công chính thức là ảnh nhóm đã chốt: **A làm DL và credit-g; B làm GBDT, House và cải tiến; C làm nền tảng đánh giá, Students, thống kê và tổng hợp báo cáo/slide**. Bảng vai trò trong tài liệu Word cũ khác ảnh này.

**C có thể bắt đầu tổng hợp từ CSV đã hoàn thành.** B đã có code, kết quả House, baseline GBDT trên credit-g, learning curve, numerical embedding, ensemble và bagging. B chưa chạy các thí nghiệm Students thuộc phần C.

## 1. Phần B đã hoàn thành

| Hạng mục | Đã làm và kiểm tra |
|---|---|
| GBDT | XGBoost, LightGBM, CatBoost; giao diện fit/predict/predict_proba, tiền xử lý fit trên train và early stopping trên validation |
| Tuning | 20 trial Optuna cho mỗi mô hình có tuning; runner B dùng RandomSampler với seed cố định; TabPFN không tuning |
| Credit-g | 3 GBDT × 15 lượt = **45 lượt**, dùng split 5-fold × 3 lần lặp |
| House | 8 mô hình/biến thể × 5 mức dữ liệu × 10 lượt = **400 lượt**, cộng 10 lượt bagging full = **410 lượt chính** |
| Learning curve | 1.000, 2.000, 5.000, 10.000 và full; cùng pool train/validation và test split; TabPFN có cap riêng |
| Numerical embedding | MLP thường so với MLP+PLE; ngưỡng quantile chỉ học từ train |
| Ensemble | CatBoost + FT-Transformer + MLP+PLE; trung bình đều và trọng số chọn trên validation; **100 kết quả**, tái sử dụng dự đoán |
| TabPFN bagging | Checkpoint v2, 3 tập con; tối đa 1.000 mẫu/thành viên; chạy 10 lượt ở full |
| Báo cáo | Nội dung kết quả House và chương cải tiến, bảng mean ± sample std, bảng thời gian, biểu đồ và kiểm định thăm dò |
| Kiểm tra | Lần chạy B có **22/22 test code qua**; tính lại metric từ dự đoán, đối chiếu split; resume giữ nguyên 510 bản ghi House và SHA-256 CSV |

Các mô hình/biến thể House: `xgboost`, `lightgbm`, `catboost`, `mlp`, `resnet`, `ft_transformer`, `mlp_ple`, `tabpfn`, `tabpfn_bagging`. Bagging chỉ có mức full. Hai tên ensemble dài trong CSV biểu thị phương pháp và danh sách thành viên, không phải dữ liệu bị ghi trùng.

## 2. C lấy kết quả ở đâu

| File/thư mục | C dùng để làm gì |
|---|---|
| [CSV House](results/part_b/house_final/results.csv) | Đầu vào chính cho tổng hợp/kiểm định House: **3.060 dòng metric**, tương ứng 410 lượt chính + 100 kết quả ensemble |
| [CSV credit-g](results/part_b/credit_g/results.csv) | Ghép với DL của A: **180 dòng metric**, tương ứng 45 lượt GBDT |
| [Tổng hợp House](report/part_b/house/metrics_summary.csv) | Mean, sample std và số lượt; mọi nhóm hiện có đủ 10 lượt |
| [Báo cáo House](report/part_b/house/report.html) | Đọc kết quả kèm bảng, biểu đồ và giới hạn |
| [Nội dung báo cáo dạng text](report/part_b/house/report_vi.txt) | Lấy phần kết quả House và chương cải tiến để biên tập vào báo cáo chung |
| [Learning curve](report/part_b/house/learning_curve.png) | Hình hiệu năng theo kích thước dữ liệu |
| [So sánh full](report/part_b/house/full_comparison.png) | Hình mean ± std của các mô hình ở full |
| [Kiểm định theo câu hỏi phương pháp](report/part_b/house/paired_comparisons.csv) | 9 cặp, có Wilcoxon/Holm, corrected t-test/Holm và CI hiệu số |
| [Toàn bộ cặp để đối chiếu](report/part_b/house/all_pairs_exploratory.csv) | 55 cặp, hiệu chỉnh Holm riêng trên toàn bộ nhóm này |
| [Kế hoạch so sánh](report/part_b/house/comparison_plan.json) | Biết chính xác cặp nào thuộc nhóm kiểm định chính và cách hiệu chỉnh |
| [Review House](results/part_b/house_final/review.json) | Bằng chứng kiểm tra 410/410 lượt chính, 100 ensemble, không lỗi |
| [Review resume](results/part_b/house_final/resume_review.json) | Bằng chứng chạy lại không đổi CSV và không ghi trùng |
| [Audit dữ liệu](results/data_audit/) | Số mẫu, feature, missing, lớp và fingerprint của dữ liệu đã tải |
| [Review theo plan B](report/part_b/plan_review.txt) | Đối chiếu từng đầu việc với bằng chứng hoàn thành |

Trong mỗi thư mục kết quả: `manifest.json` ghi giao thức, thiết bị, phiên bản thư viện và fingerprint; `records/` giữ từng lượt; `trials/*/best.json` và trial JSON giữ tham số, điểm validation và ngân sách tuning; `provenance/` lưu manifest nguồn của kết quả được nhập tương thích.

**Chỉ dùng `house_final` làm bộ kết quả House chính thức của B.** Các thư mục `house_pilot`, `house_mps_pilot`, `house_main`, `house_gpu_aux`, `house_tabpfn` là pilot hoặc trung gian, đã được bỏ qua trong Git. Không cộng chúng vào kết quả cuối.

## 3. Quy ước CSV và cách ghép kết quả

CSV có các cột:

```text
dataset, model, run_id, n_train, metric, value, train_time, infer_time,
params, n_fit, n_val, tune_time, train_size
```

- Mỗi dòng là **một metric**, không phải một lượt huấn luyện. House có 6 metric/lượt; credit-g có 4 metric/lượt.
- `run_id` bắt đầu từ 0; chỉ ghép cặp khi cùng dataset, cùng split, cùng mức dữ liệu và cùng metric. Trùng số `run_id` giữa hai file chưa đủ chứng minh cùng split.
- `train_size` là nhãn mức: `full`, `1000`, `2000`, `5000`, `10000`. **Nhóm theo nhãn này**, không nhóm full theo chính xác `n_train`: House full có 17.290 hoặc 17.291 dòng tùy fold.
- `n_train = n_fit + n_val`, là pool trước khi tách validation. Chẳng hạn mức 1.000 thường có 800 dòng fit và 200 validation. TabPFN còn có giới hạn context riêng bên dưới.
- Tổng hợp theo `(dataset, model, train_size, metric)`; dùng sample std (`ddof=1`). So sánh hai mô hình bằng cách căn chỉnh `run_id` trong cùng nhóm.
- `train_time` và `infer_time` lặp trên các dòng metric của cùng lượt. Lấy một dòng/lượt trước khi tổng hợp thời gian.
- `tune_time` cũng được tái sử dụng qua các split/mức dữ liệu. **Không cộng toàn bộ cột này** để suy ra tổng thời gian tuning; xem từng study trong `trials/`.

Ví dụ lấy benchmark House ở full, dùng từ thư mục gốc repo:

```python
import pandas as pd

df = pd.read_csv("results/part_b/house_final/results.csv",
                 dtype={"train_size": "string"})
full = df[(df["train_size"] == "full") & (df["metric"] == "rmse")]
assert not full.duplicated(["model", "run_id"]).any()
scores = full.pivot(index="run_id", columns="model", values="value")
assert scores.notna().all().all()
table = full.groupby("model")["value"].agg(["mean", "std", "count"])
```

Khi nhận CSV từ A, chuẩn hóa `train_size` theo cấu hình lần chạy của A. Không gán toàn bộ learning curve thành full, hoặc suy ra full từ giá trị lớn nhất nếu chưa biết file đó có chứa full hay không. House trong file B đã có cả DL và GBDT; tránh cộng lại cùng kết quả từ một file khác.

## 4. Những điểm C cần giữ đúng khi phân tích

**Metric và target**

| Dataset | Metric chính | Cách đọc |
|---|---|---|
| `credit_g` | `roc_auc` | Cao hơn tốt hơn; nhãn good=0, bad=1; F1 dùng bad làm lớp dương; benchmark không dùng cost matrix gốc |
| `house_sales` | `rmse` | Thấp hơn tốt hơn; là **RMSE log giá**, vì target OpenML 44051 đã là log; không log lần nữa |
| `students` | `macro_f1` | Cao hơn tốt hơn; B chưa có kết quả thực nghiệm Students |

House còn có `mae_log`, `r2_log`, `rmse_raw`, `mae_raw`, `r2_raw`; ba metric raw được tính sau `exp`. Không trộn metric log với metric giá gốc.

**Giao thức và giới hạn**

- House: 5-fold × 2 lần lặp = 10 lượt; credit-g: 5-fold × 3 = 15 lượt. Validation lấy 20% từ train ngoài. File split dùng chung nằm ở `splits/`, có metadata kiểm tra cấu hình và fingerprint.
- B dùng `first_split`: tuning trên split đầu rồi tái dùng. Điều này có thể làm kết quả lạc quan ở các split sau. Cần ghi rõ trong báo cáo; cùng giao thức không loại bỏ nguy cơ này. Runner hỗ trợ `per_split`, nhưng muốn đổi phải dùng cấu hình/output mới và thống nhất giữa các mô hình.
- Runner B dùng Optuna **RandomSampler**. Hàm tune gốc của A dùng **TPE**. Khi ghép credit-g từ A, kiểm tra và công khai khác biệt này; không mô tả chúng như một quy trình tuning hoàn toàn giống nhau.
- Hàm `tabgbdt.tune` khi gọi riêng cũng dùng **TPE**. Các CSV bàn giao ở trên được tạo qua runner B; C cần chọn rõ quy trình khi tái sử dụng code.
- TabPFN dùng **checkpoint v2**, gói đã kiểm tra là `tabpfn==10.3.0`. Đây là hai loại phiên bản khác nhau. Trên House, tối đa **1.000 dòng fit/thành viên**; bagging dùng 3 tập con. Trục learning curve biểu thị kích thước pool trước cap, không phải TabPFN đã dùng toàn bộ pool.
- MLP và MLP+PLE được tuning riêng với cùng số trial; đây là so sánh hai biến thể sau tuning, chưa phải ablation giữ cố định mọi siêu tham số backbone.
- Ensemble chọn trọng số trên validation và gộp dự đoán ở thang log. Thời gian ensemble là tổng chi phí thành viên cộng kết hợp, không phải một lượt train lại độc lập.
- Mọi cấu hình chạy `"device": "cuda"`: XGBoost và CatBoost chạy GPU, LightGBM luôn chạy CPU, các mô hình DL và TabPFN chạy GPU. Xem manifest khi diễn giải thời gian; không gộp thời gian từ các máy hoặc thiết bị khác nhau như cùng điều kiện.

**Kiểm định**

Các fold phụ thuộc nhau. B đã cung cấp Wilcoxon + Holm và corrected resampled t-test + Holm; khoảng tin cậy có hiệu chỉnh chồng lặp CV nhưng là CI từng cặp, không phải CI đồng thời sau Holm. Có các cặp mà hai phép kiểm định chưa nhất quán.

Nhóm 9 cặp theo câu hỏi phương pháp và nhóm chẩn đoán 55 cặp được hiệu chỉnh riêng. Đây là phân tích thăm dò, không đăng ký trước khi thu thập dữ liệu. C cần chốt nhóm so sánh chính thức cho báo cáo chung, nêu rõ lý do và giới hạn; không chọn cặp vì có p-value thuận lợi. Điểm trung bình tốt nhất không tự chứng minh ưu thế có ý nghĩa thống kê.

## 5. Code B để C dùng tiếp

| Module/script | Vai trò |
|---|---|
| `tabgbdt/` | 3 GBDT, preprocessing và Optuna |
| `experiments/models.py` | Registry chung cho GBDT, DL, MLP+PLE, TabPFN v2 và bagging |
| `experiments/runner.py` | Chạy, lưu từng trial/lượt, resume và xuất CSV |
| `experiments/house_data.py` | Cache dữ liệu, fingerprint, target/metric House |
| `experiments/numerical_embeddings.py` | MLP+PLE |
| `experiments/ensemble.py` | Ensemble đều và trọng số validation |
| `experiments/summarize.py` | Tổng hợp, biểu đồ, kiểm định thăm dò, báo cáo |
| `scripts/review_b.py` | Kiểm tra kết quả từ file dự đoán và split |
| `tabdl/data.py`, `tabdl/metrics.py` | Helper chung đang có; C cần review/hoàn thiện theo giao thức cuối của nhóm |

Giao diện mô hình:

```python
from experiments.models import get_model

model = get_model(name, task, cat_cols, params=params,
                  seed=seed, device=device, n_classes=n_classes)
model.fit(X_tr, y_tr, X_val, y_val)
prediction = model.predict(X_test)
# Phân loại: model.predict_proba(X_test)
```

`load_dataset(name)` trả về đối tượng `Dataset` với thuộc tính `.X`, `.y`, `.cat_cols`, `.task`, `.classes`, không phải tuple. `students` đã được khai báo với OpenML ID **46960**; khai báo ID không có nghĩa đã tải/chạy xong.

Từ máy C, cài môi trường theo README. Để tổng hợp CSV đã có, dùng requirements cơ bản; TabPFN chỉ cần khi chạy lại mô hình đó. Ví dụ xuất kết quả tổng hợp riêng của C:

```bash
sh scripts/python_b.sh scripts/summarize_b.py \
  --root results/part_b/house_final --out report/part_c/house_from_b
sh scripts/python_b.sh scripts/summarize_b.py \
  --root results/part_b/credit_g --out report/part_c/credit_from_b
```

**Dự đoán `.npz`, cache dữ liệu, checkpoint và `.venv` không đi kèm Git.** C có thể tổng hợp CSV vì manifest, records và trial JSON nhỏ có trong bộ bàn giao. `review_b.py` hoặc tạo lại ensemble cần predictions; muốn làm các việc đó phải nhận riêng thư mục dự đoán từ B hoặc tái chạy trên môi trường phù hợp. Thiếu `.npz` trên máy mới không có nghĩa CSV đã bàn giao bị hỏng. Lần kiểm tra tại máy B được lưu trong `review.json` và `resume_review.json`.

Manifest kiểm tra môi trường, dữ liệu và cấu hình. Khi đổi máy/device/budget, tạo config với `out` mới; với `--config`, chỉ `--models` và `--max-runs` được dùng để chọn phạm vi. `house_final.json` dùng MPS nên không chạy nguyên cấu hình đó trên máy chỉ có CPU/CUDA. Notebook Colab đã kiểm tra cấu trúc và cú pháp, chưa chạy thực tế trên Colab.

## 6. C tiếp tục theo thứ tự nào

1. **Nhận đúng bộ bàn giao**, đọc manifest, review và CSV chính thức; xác nhận có code/kết quả B trong checkout.
2. **Nhận kết quả credit-g từ A**, kiểm tra split, seed, lớp dương, số trial, sampler và nhãn mức dữ liệu trước khi ghép với 3 GBDT của B.
3. **Hoàn thiện phần dùng chung của C**: dataset/split/metric, bảng đặc tính cả 3 dataset, script thống kê toàn nhóm; thống nhất baseline Logistic/Linear theo đề cương.
4. **Chạy Students** theo ảnh phân công: thực nghiệm chính rồi S1–S5, gồm learning curve, feature heterogeneity, categorical, nhóm feature theo thời điểm và SHAP. B chưa thực hiện các thí nghiệm này.
5. **Tổng hợp 3 dataset**: mean ± sample std, thời gian, kiểm định ghép cặp và Holm theo nhóm so sánh đã nêu rõ. Kết luận từ 3 dataset cần giới hạn phạm vi; không coi các fold là độc lập.
6. **Ráp báo cáo và slide**: lấy phần House/cải tiến của B để biên tập, viết phần C theo phân công, đối chiếu ký hiệu/metric/phiên bản và hoàn thiện tham khảo.

Ví dụ khởi đầu chạy thử GBDT trên Students bằng runner B, output riêng:

```bash
sh scripts/python_b.sh scripts/run_gbdt.py --dataset students \
  --models xgboost lightgbm catboost --n-splits 5 --n-repeats 2 \
  --n-trials 1 --n-estimators 100 --max-runs 1 \
  --out results/part_c/students_gbdt_pilot
```

Đây là **pilot chưa chạy**, không dùng làm kết quả chính. Khi chuyển sang thí nghiệm chính, chọn ngân sách đã thống nhất với nhóm và output mới; dùng chung file split cho các mô hình Students.

## 7. Kết quả full để C đối chiếu nhanh

RMSE **log giá**, mean ± sample std qua 10 lượt:

| Mô hình/biến thể | Mean | Std |
|---|---:|---:|
| Ensemble trọng số validation | 0,165399 | 0,003383 |
| LightGBM — mô hình đơn có điểm trung bình thấp nhất | 0,166235 | 0,003610 |
| MLP | 0,179124 | 0,003310 |
| MLP+PLE | 0,171997 | 0,003900 |
| TabPFN v2, cap 1.000 | 0,177693 | 0,004272 |
| TabPFN bagging 3 tập con | 0,171562 | 0,003738 |

Bảng đầy đủ nằm trong báo cáo và CSV. Các con số này mô tả điểm số, không thay thế kết luận kiểm định.

## 8. Trạng thái Git khi bàn giao

Code/kết quả B đã được lưu trong commit local **`c924053`** (`Implement member B GBDT and House Sales experiments`). Lần push trước trong chat bị GitHub trả 403 do tài khoản `lyth221` chưa có quyền ghi vào repo `Sepopur0/Machine-learning-261-master`; chưa xác nhận push thành công sau lần đó.

Người nhận cần có commit/code/kết quả tương ứng trên checkout hoặc nhận thư mục bàn giao đầy đủ. ZIP `output/part_b_source.zip` chỉ phục vụ đưa source lên Colab, **không kèm kết quả và báo cáo**. Ghi chú này được bổ sung sau commit B nói trên.
