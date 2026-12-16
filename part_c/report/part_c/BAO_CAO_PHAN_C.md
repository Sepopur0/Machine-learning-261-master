# Báo cáo phần C: thống kê, kiểm tra giao thức, Students

Cập nhật 16/12/2026: nhóm đã chạy lại cả ba phần và gộp vào `results/all/` (bản cũ nằm ở `results/archived/`). Mọi số liệu dưới đây được tính lại từ các `results.csv` và `records/` trong `results/all/` (`credit_g_gbdt`, `credit_g_dl`, `house_sales`, `students_*`) bằng `scripts/compare_models.py`, `scripts/part_c_extra.py` và `scripts/audit_protocol.py`. Bảng đầy đủ nằm trong `report/part_c/`. **Chưa kiểm chứng trên dữ liệu OpenML thật và chưa chạy lại mô hình**; không chạy được `tests/test_part_c.py` vì môi trường kiểm tra không có torch.

## 1. Kiểm tra giao thức (việc 1)

**Không có lỗi giao thức** (trên bản chạy lại). Cùng dataset thì n_trials, n_splits, n_repeats, seed, val_fraction, tuning_mode đều khớp; fingerprint dữ liệu của A và B trên credit_g trùng nhau; n_train/n_test khớp giữa mọi mô hình theo từng run_id (bằng chứng các mô hình dùng cùng split); mọi nghiên cứu Optuna có đúng 20 trial; môi trường (thư viện, phiên bản) giống nhau ở cả bốn lần chạy.

**Cảnh báo cần xử lý hoặc nêu trong báo cáo** (đầy đủ ở `audit_protocol.txt`):

| # | Phát hiện | Ảnh hưởng | Đề xuất |
|---|---|---|---|
| 1 | `splits/students.json` và `results/data_audit/students.json` vẫn không có trong repo (credit_g, house_sales có). Đã có `report/all/dataset_profile/dataset_profile.csv`: Students 4.424 mẫu, 36 feature (19 số, 17 categorical), 3 lớp, lớp nhỏ nhất 17,9% | Split Students tái tạo được từ seed nhưng chưa khóa; số liệu mô tả dataset đã có | Commit `splits/students.json` (và data_audit nếu muốn đủ bộ) |
| 2 | **TabPFN trên House chỉ fit ≤ 1000 mẫu** (`tabpfn_max_train=1000`) trong khi các mô hình khác dùng ~13.800 mẫu fit | Hạng 6/7 của TabPFN trên House phản ánh giới hạn này, không phải năng lực TabPFN | Ghi rõ. Dùng `TabPFN v2 bagging` (0,1715) cho so sánh công bằng hơn; không đưa hạng của TabPFN House vào kết luận RQ |
| 3 | ~~GBDT credit_g chỉ có mức full~~ **Đã xử lý:** bản chạy lại có GBDT ở 100/200/500/full | Có learning curve DL vs GBDT trên credit_g | Không cần làm thêm |
| 4 | `students`: XGBoost và ResNet chỉ có mức `full`; House: `tabpfn_bagging` chỉ có `full` | `gap_by_size` trong `compare.py` chọn "tốt nhất" từ tập mô hình khác nhau ở từng mức, làm xu hướng theo kích thước bị lẫn | Dùng bảng `extra/gap_by_size_common_*.csv` (chỉ mô hình có ở mọi mức) |
| 5 | Siêu tham số tuning một lần trên dữ liệu đầy đủ (`first_split`), dùng lại cho mức 500/1000/2000 | Có thể bất lợi cho DL ở dữ liệu nhỏ hơn GBDT; làm RQ2 thiên về GBDT | Nêu là hạn chế; nếu còn GPU, tuning lại riêng cho mức nhỏ nhất |
| 6 | `max_epochs`, `patience`, `batch_size`, `tabpfn_max_train` khác nhau giữa 3 dataset (200/100/50 epoch, v.v.) | Hợp lệ vì giữ nguyên trong từng dataset, nhưng xếp hạng trung bình liên dataset trộn các ngân sách khác nhau | Nêu trong báo cáo; hạng trung bình chỉ mô tả |
| 7 | `DEFAULT_PAIRS` của `compare.py` so mọi mô hình với CatBoost, mà CatBoost chỉ hạng 4 trên credit_g/students | Không có cặp "DL tốt nhất vs GBDT tốt nhất" nên dễ kết luận lệch | Dùng `extra/best_vs_best.csv` (post-hoc, ghi rõ) |
| 8 | Wilcoxon và corrected t-test **mâu thuẫn mạnh** trên 5×3 CV (vd Students, TabPFN vs CatBoost: Wilcoxon p=0,008 nhưng corrected t p=0,39) | Wilcoxon không hiệu chỉnh tương quan giữa các lượt CV lặp nên quá dễ "có ý nghĩa" | **Quy tắc kết luận:** chỉ gọi là khác biệt khi corrected t (sau Holm) < 0,05; Wilcoxon chỉ để kiểm tra độ vững |

## 2. Kết quả chính (full, mean ± std qua các lượt)

**credit_g** (ROC-AUC, 15 lượt, cao hơn là tốt): TabPFN 0,7891 ± 0,0440; XGBoost 0,7888 ± 0,0340; MLP 0,7820; CatBoost 0,7809; LightGBM 0,7777; ResNet 0,7734; FT-Transformer 0,7730.

**students** (macro-F1, 15 lượt): TabPFN 0,7160 ± 0,0188; XGBoost 0,7077; LightGBM 0,7060; CatBoost 0,7034; ResNet 0,7005; MLP 0,6968; FT-Transformer 0,6896.

**house_sales** (RMSE trên log giá, 10 lượt, thấp hơn là tốt): LightGBM 0,1662 ± 0,0036; Ensemble (trọng số validation) 0,1665; Ensemble (đều) 0,1670; XGBoost 0,1674; MLP+PLE 0,1696; TabPFN bagging 0,1715; FT-Transformer 0,1738; CatBoost 0,1746 ± 0,0064; ResNet 0,1763; TabPFN v2 (≤1000 mẫu) 0,1776; MLP 0,1797. (Bản chạy lại làm CatBoost và hai ensemble đổi giá trị so với bản cũ; các mô hình khác không đổi.)

## 3. Trả lời câu hỏi nghiên cứu (đọc kèm cảnh báo ở mục 1)

Tên RQ dưới đây là cách gọi tắt của người viết; đối chiếu với mục 2 của dàn ý.

**RQ1: DL có đuổi kịp GBDT không?**
- Trên credit_g và Students, **không có cặp nào khác biệt có ý nghĩa**. Các mô hình đều nằm trong khoảng 1 độ lệch chuẩn của nhau. Ví dụ DL tốt nhất vs GBDT tốt nhất: credit_g MLP − XGBoost = −0,0068 (CI 95% −0,035 đến 0,022; corrected t p=0,62); Students ResNet − XGBoost = −0,0071 (CI −0,024 đến 0,010; p=0,39). Kết luận đúng là "chưa đủ bằng chứng để nói khác biệt", không phải "ngang nhau".
- Trên House, GBDT hơn DL **nhất quán và có ý nghĩa**: FT-Transformer − LightGBM = −0,0076 RMSE (CI −0,0098 đến −0,0053; corrected t Holm p<0,001; LightGBM thắng ở mọi lượt trong 10 lượt). Đây là kết quả post-hoc (mô hình tốt nhất chọn theo mean). MLP+PLE (0,1696) tốt hơn MLP thường (0,1797) nhưng mình chưa kiểm định cặp cho so sánh này.

**RQ2: DL/TabPFN thế nào khi dữ liệu ít?** (Students, mô hình có ở mọi mức; `extra/gap_by_size_common_students.csv`)
- Khoảng cách MLP/FT-Transformer so với LightGBM **thu hẹp khi dữ liệu tăng**: −0,0557 (n=500), −0,0295 (1000), −0,0166 (2000), −0,0092 (full). Hướng đi phù hợp giả thuyết "DL cần nhiều dữ liệu", nhưng ở n=500 khoảng tin cậy rất rộng (FT-Transformer − LightGBM: −0,097, CI −0,219 đến 0,025) và không cặp nào có ý nghĩa sau hiệu chỉnh. Hạn chế #5 có thể làm DL bất lợi hơn thực tế.
- TabPFN dẫn LightGBM ở cả 4 mức (+0,0266; +0,0276; +0,0127; +0,0101) nhưng **không có ý nghĩa** (corrected t Holm 0,75; 0,14; 0,40; 0,53). Cặp duy nhất có ý nghĩa sau Holm: TabPFN vs CatBoost ở n=1000 (+0,0316, p=0,011). Không nên khái quát từ một cặp.
- credit_g: không đủ bằng chứng ở mọi mức (100, 200, 500, full). Khoảng tin cậy rất rộng ở n=100 (TabPFN − XGBoost +0,032, CI −0,128 đến 0,193); chỉ Wilcoxon đạt ngưỡng một lần (n=100), nên không kết luận.

**RQ3: khoảng cách DL − GBDT có đổi theo loại đặc trưng không?** (Students, so với CatBoost; `extra/variant_gaps.csv`, `variant_gap_change.csv`)
- Có gợi ý theo hướng giả thuyết: lợi thế của TabPFN so với CatBoost là +0,0176 khi chỉ dùng đặc trưng số, nhưng −0,0157 khi chỉ dùng categorical. Tuy vậy mọi khoảng tin cậy đều chứa 0, và kiểm định thay đổi gap (corrected t Holm) đều bằng 1,0. **Không kết luận được.** Wilcoxon cho vài giá trị nhỏ (vd TabPFN, categorical_only, p Holm=0,002) nhưng bị loại theo quy tắc #8.
- Nhiễu nhận diện: chỉ giữ đặc trưng categorical (bỏ số) làm macro-F1 giảm 0,20 đến 0,23 cho mọi mô hình, còn chỉ giữ đặc trưng số (bỏ categorical) chỉ giảm 0,02 đến 0,05 (`variants_*`). Hai biến thể khác nhau cả về lượng thông tin, không chỉ về loại đặc trưng.
- Nhóm thời gian (S4): `no_sem` (bỏ cả kỳ 1 và kỳ 2, chỉ còn thông tin lúc nhập học) giảm 0,17 đến 0,20; `no_sem2` (bỏ kỳ 2) giảm 0,03 đến 0,05. Điều này nói về **giá trị thông tin theo thời gian**, áp dụng cho mọi mô hình như nhau, không phải về khác biệt DL/GBDT.

## 4. Chưa làm được

- SHAP (S5, `report/all/explain/`, mô hình CatBoost) và bảng thuộc tính dataset (`report/all/dataset_profile/`) do nhóm tạo; mình chưa đưa vào báo cáo này ngoài một nhận xét: số môn đạt ở kỳ 2 và kỳ 1 là hai đặc trưng quan trọng nhất, phù hợp với kết quả `no_sem`.
- Chạy `pytest tests/test_part_c.py` (cần torch).
- Kiểm định cặp MLP vs MLP+PLE (House).
- Các mục RQ ở trên chưa có kiểm định đa dataset (chỉ 3 dataset): hạng trung bình qua dataset chỉ để mô tả.

## 5. Nhóm so sánh chính thức

Mục 3 ở trên dùng các cặp "tốt nhất theo mean" (post-hoc). Phiên bản chính thức đề xuất cho báo cáo chung chọn đại diện theo điểm validation khi tuning và Holm theo họ; xem `KE_HOACH_SO_SANH.md` và `official/`. Nếu hai phần khác nhau thì **dùng `official/`**. Kết luận định tính không đổi, thêm một phát hiện: trên House, TabPFN hơn LightGBM có ý nghĩa ở mức 1.000, 2.000 và 5.000 dòng (p Holm 0,019 đến 0,031), nhưng từ 2.000 dòng trở lên TabPFN chỉ fit 1.000 dòng nên mất lợi thế ở dữ liệu lớn có thể do giới hạn này.
