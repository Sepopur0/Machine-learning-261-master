# Kế hoạch so sánh chính thức (đề xuất của phần C, cần nhóm xác nhận)

`HANDOFF_B_TO_C.md` yêu cầu C chốt nhóm so sánh chính thức cho báo cáo chung, nêu lý do và giới hạn. Văn bản này là đề xuất; sau khi cả nhóm đồng ý thì khóa lại. Mã tạo kết quả: `scripts/official_comparisons.py`; số liệu: `report/part_c/official/`.

## 1. Nguyên tắc

1. **Đại diện mỗi nhóm chọn theo điểm validation khi tuning, không theo điểm test.** `best.json` ghi log-loss (phân loại) hoặc RMSE (hồi quy) trên tập validation của split tuning; điểm thấp nhất thắng. Cách này tránh chọn mô hình vì thấy kết quả test thuận lợi. TabPFN không tuning nên là đại diện riêng.
2. **Cặp so sánh đi theo câu hỏi nghiên cứu**, không theo p-value.
3. **Holm** trong từng họ nêu dưới đây. Hai họ riêng không hiệu chỉnh chéo nhau.
4. **Quy tắc kết luận:** chỉ gọi là khác biệt có ý nghĩa khi **corrected resampled t-test sau Holm < 0,05**. Wilcoxon + Holm chỉ kiểm tra độ vững. Nếu chỉ Wilcoxon đạt ngưỡng thì ghi "không kết luận" (Wilcoxon không hiệu chỉnh chồng lặp giữa các fold nên dễ dương tính giả). Không suy ra "ngang nhau" từ p lớn.
5. Không kiểm định giữa các dataset (chỉ 3 dataset); hạng trung bình chỉ để mô tả.

## 2. Họ so sánh

| Họ | Phạm vi | Phép thử | Holm trên |
|---|---|---|---|
| RQ1 | từng dataset, mức full | DL vs GBDT; TabPFN vs GBDT; TabPFN vs DL | 3 phép thử/dataset |
| RQ2 | từng dataset có learning curve (Students, House) | 3 phép thử như trên ở từng mức dữ liệu; đại diện chọn trong các mô hình có mặt ở mọi mức | các mức, theo từng phép thử |
| RQ3 | Students, 4 biến thể so với "all" | thay đổi của (DL − GBDT) và (TabPFN − GBDT) so với "all" | 8 phép thử |
| Nhạy cảm | House | TabPFN bagging vs GBDT | không hiệu chỉnh (ngoài họ) |

Đại diện (xem `official/plan.json`, tính trên `results/all/`): credit_g: MLP, XGBoost; House: FT-Transformer, LightGBM; Students (RQ1): FT-Transformer, XGBoost; Students (RQ2, RQ3): FT-Transformer, CatBoost, vì XGBoost và ResNet chỉ có mức full.

Câu hỏi riêng của House do B đặt (MLP vs MLP+PLE, ensemble, bagging) vẫn theo `report/part_b/house/comparison_plan.json`, không trùng họ này.

## 3. Kết quả theo kế hoạch

- **RQ1:** chỉ **House** có khác biệt có ý nghĩa và vững: LightGBM hơn FT-Transformer (0,0076 RMSE) và hơn TabPFN (0,0114); FT-Transformer hơn TabPFN (0,0038, p Holm 0,011). Trên credit_g và Students không phép thử nào đạt ngưỡng; ở Students ba phép thử chỉ có Wilcoxon đạt, nên không kết luận.
- **RQ2:** trên **House**, TabPFN hơn LightGBM có ý nghĩa ở mức 1.000, 2.000 và 5.000 dòng (+0,034, +0,022, +0,008; p Holm lần lượt 0,031, 0,019, 0,031), rồi mất lợi thế ở 10.000 và đảo chiều ở full. Từ mức 2.000 trở lên TabPFN chỉ fit 1.000 dòng, nên mất lợi thế ở dữ liệu lớn có thể do giới hạn này (không thể tách bạch từ dữ liệu hiện có). DL (FT-Transformer) không khác LightGBM ở mức nhỏ. Trên **Students**, chỉ TabPFN vs CatBoost ở 1.000 dòng có ý nghĩa (+0,032, p Holm 0,011); các mức khác không kết luận. credit_g (100 đến full): không phép thử nào đạt ngưỡng.
- **RQ3:** không phép thử nào đạt ngưỡng; hướng đi (TabPFN hơn CatBoost nhiều hơn khi chỉ còn đặc trưng số, kém hơn khi chỉ còn categorical) chưa có bằng chứng thống kê.

## 4. Giới hạn của kế hoạch

- Kế hoạch được đề xuất **sau khi kết quả đã có trong repo**, nên không phải đăng ký trước. Việc chọn đại diện theo validation và việc bám câu hỏi nghiên cứu giảm rủi ro chọn thiên vị nhưng không loại bỏ hoàn toàn.
- Điểm validation lấy từ một split tuning (`first_split`) và từ hai quy trình khác nhau trên credit_g (A dùng TPE, B dùng RandomSampler), nên chọn đại diện ở credit_g có nhiễu.
- CI là từng cặp, không đồng thời sau Holm.
- RQ2 và RQ3 chia thành nhiều phép thử trên mẫu nhỏ (10 đến 15 lượt), nên công suất thấp: "không đủ bằng chứng" không có nghĩa là không có khác biệt.
