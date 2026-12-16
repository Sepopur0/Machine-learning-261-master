# Kết quả theo nhóm so sánh chính thức (đề xuất)

advantage > 0: mô hình A tốt hơn B (đã đổi dấu với metric thấp-tốt-hơn). CI 95% từng cặp, hiệu chỉnh chồng lặp CV, không đồng thời.

## Đại diện mỗi nhóm (chọn theo điểm validation khi tuning, không dùng test)

```json
{
 "credit_g": {
  "metric": "roc_auc",
  "rq1_dl": "mlp",
  "rq1_gbdt": "xgboost",
  "rq2_dl": "mlp",
  "rq2_gbdt": "xgboost",
  "sizes": [
   "100",
   "200",
   "500",
   "full"
  ]
 },
 "house_sales": {
  "metric": "rmse",
  "rq1_dl": "ft_transformer",
  "rq1_gbdt": "lightgbm",
  "rq2_dl": "ft_transformer",
  "rq2_gbdt": "lightgbm",
  "sizes": [
   "1000",
   "2000",
   "5000",
   "10000",
   "full"
  ]
 },
 "students": {
  "metric": "macro_f1",
  "rq1_dl": "ft_transformer",
  "rq1_gbdt": "xgboost",
  "rq2_dl": "ft_transformer",
  "rq2_gbdt": "catboost",
  "sizes": [
   "500",
   "1000",
   "2000",
   "full"
  ]
 },
 "students_rq3": {
  "gbdt_reference": "catboost",
  "dl": "ft_transformer",
  "variants": [
   "all",
   "numeric_only",
   "categorical_only",
   "no_sem2",
   "no_sem"
  ]
 }
}
```

## RQ1 (mức full)

| dataset | size | contrast | model_a | model_b | advantage_a | ci_low | ci_high | wilcoxon_p_holm | corrected_t_p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| credit_g | full | DL vs GBDT | mlp | xgboost | -0.0068 | -0.0352 | 0.0216 | 0.9084 | 1.0000 | không đủ bằng chứng |
| credit_g | full | TabPFN vs GBDT | tabpfn | xgboost | 2.54e-04 | -0.0179 | 0.0184 | 0.9341 | 1.0000 | không đủ bằng chứng |
| credit_g | full | TabPFN vs DL | tabpfn | mlp | 0.0070 | -0.0223 | 0.0364 | 0.9084 | 1.0000 | không đủ bằng chứng |
| house_sales | full | DL vs GBDT | ft_transformer | lightgbm | -0.0076 | -0.0098 | -0.0053 | 0.0059 | 7.65e-05 | có ý nghĩa (vững) |
| house_sales | full | TabPFN vs GBDT | tabpfn | lightgbm | -0.0114 | -0.0132 | -0.0095 | 0.0059 | 6.81e-07 | có ý nghĩa (vững) |
| house_sales | full | TabPFN vs DL | tabpfn | ft_transformer | -0.0038 | -0.0066 | -0.0011 | 0.0059 | 0.0111 | có ý nghĩa (vững) |
| students | full | DL vs GBDT | ft_transformer | xgboost | -0.0181 | -0.0389 | 0.0027 | 0.0067 | 0.1658 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| students | full | TabPFN vs GBDT | tabpfn | xgboost | 0.0084 | -0.0079 | 0.0246 | 0.0479 | 0.2887 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| students | full | TabPFN vs DL | tabpfn | ft_transformer | 0.0265 | 0.0055 | 0.0474 | 1.83e-04 | 0.0509 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |

## Nhạy cảm (ngoài họ Holm)

| dataset | size | contrast | model_a | model_b | advantage_a | ci_low | ci_high |
|---|---|---|---|---|---|---|---|
| house_sales | full | TabPFN bagging vs GBDT | tabpfn_bagging | lightgbm | -0.0053 | -0.0068 | -0.0038 |

## RQ2: theo kích thước dữ liệu

| dataset | size | contrast | model_a | model_b | advantage_a | ci_low | ci_high | wilcoxon_p_holm | corrected_t_p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| credit_g | 100 | DL vs GBDT | mlp | xgboost | -0.0286 | -0.2785 | 0.2213 | 0.6056 | 1.0000 | không đủ bằng chứng |
| credit_g | 100 | TabPFN vs GBDT | tabpfn | xgboost | 0.0322 | -0.1282 | 0.1926 | 0.0269 | 1.0000 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| credit_g | 100 | TabPFN vs DL | tabpfn | mlp | 0.0608 | -0.2046 | 0.3262 | 0.1023 | 1.0000 | không đủ bằng chứng |
| credit_g | 200 | DL vs GBDT | mlp | xgboost | -0.0151 | -0.0618 | 0.0316 | 0.0862 | 1.0000 | không đủ bằng chứng |
| credit_g | 200 | TabPFN vs GBDT | tabpfn | xgboost | 0.0038 | -0.0531 | 0.0606 | 1.0000 | 1.0000 | không đủ bằng chứng |
| credit_g | 200 | TabPFN vs DL | tabpfn | mlp | 0.0189 | -0.0410 | 0.0787 | 0.1060 | 1.0000 | không đủ bằng chứng |
| credit_g | 500 | DL vs GBDT | mlp | xgboost | -0.0157 | -0.0607 | 0.0294 | 0.3547 | 1.0000 | không đủ bằng chứng |
| credit_g | 500 | TabPFN vs GBDT | tabpfn | xgboost | 0.0034 | -0.0308 | 0.0376 | 1.0000 | 1.0000 | không đủ bằng chứng |
| credit_g | 500 | TabPFN vs DL | tabpfn | mlp | 0.0190 | -0.0421 | 0.0802 | 0.2140 | 1.0000 | không đủ bằng chứng |
| credit_g | full | DL vs GBDT | mlp | xgboost | -0.0068 | -0.0352 | 0.0216 | 0.6056 | 1.0000 | không đủ bằng chứng |
| credit_g | full | TabPFN vs GBDT | tabpfn | xgboost | 2.54e-04 | -0.0179 | 0.0184 | 1.0000 | 1.0000 | không đủ bằng chứng |
| credit_g | full | TabPFN vs DL | tabpfn | mlp | 0.0070 | -0.0223 | 0.0364 | 0.3303 | 1.0000 | không đủ bằng chứng |
| house_sales | 1000 | DL vs GBDT | ft_transformer | lightgbm | -5.74e-04 | -0.0346 | 0.0335 | 0.7695 | 1.0000 | không đủ bằng chứng |
| house_sales | 1000 | TabPFN vs GBDT | tabpfn | lightgbm | 0.0336 | 0.0099 | 0.0573 | 0.0098 | 0.0313 | có ý nghĩa (vững) |
| house_sales | 1000 | TabPFN vs DL | tabpfn | ft_transformer | 0.0342 | 0.0104 | 0.0579 | 0.0098 | 0.0496 | có ý nghĩa (vững) |
| house_sales | 2000 | DL vs GBDT | ft_transformer | lightgbm | 0.0022 | -0.0142 | 0.0186 | 0.3164 | 1.0000 | không đủ bằng chứng |
| house_sales | 2000 | TabPFN vs GBDT | tabpfn | lightgbm | 0.0220 | 0.0086 | 0.0355 | 0.0098 | 0.0194 | có ý nghĩa (vững) |
| house_sales | 2000 | TabPFN vs DL | tabpfn | ft_transformer | 0.0198 | 4.13e-04 | 0.0393 | 0.0098 | 0.1386 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| house_sales | 5000 | DL vs GBDT | ft_transformer | lightgbm | 8.47e-04 | -0.0065 | 0.0082 | 0.7500 | 1.0000 | không đủ bằng chứng |
| house_sales | 5000 | TabPFN vs GBDT | tabpfn | lightgbm | 0.0078 | 0.0023 | 0.0133 | 0.0098 | 0.0313 | có ý nghĩa (vững) |
| house_sales | 5000 | TabPFN vs DL | tabpfn | ft_transformer | 0.0070 | -3.30e-04 | 0.0143 | 0.0098 | 0.1386 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| house_sales | 10000 | DL vs GBDT | ft_transformer | lightgbm | -0.0027 | -0.0098 | 0.0043 | 0.1484 | 1.0000 | không đủ bằng chứng |
| house_sales | 10000 | TabPFN vs GBDT | tabpfn | lightgbm | -0.0039 | -0.0116 | 0.0038 | 0.0371 | 0.2846 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| house_sales | 10000 | TabPFN vs DL | tabpfn | ft_transformer | -0.0012 | -0.0048 | 0.0025 | 0.1602 | 0.4892 | không đủ bằng chứng |
| house_sales | full | DL vs GBDT | ft_transformer | lightgbm | -0.0076 | -0.0098 | -0.0053 | 0.0098 | 1.91e-04 | có ý nghĩa (vững) |
| house_sales | full | TabPFN vs GBDT | tabpfn | lightgbm | -0.0114 | -0.0132 | -0.0095 | 0.0098 | 1.13e-06 | có ý nghĩa (vững) |
| house_sales | full | TabPFN vs DL | tabpfn | ft_transformer | -0.0038 | -0.0066 | -0.0011 | 0.0098 | 0.0496 | có ý nghĩa (vững) |
| students | 500 | DL vs GBDT | ft_transformer | catboost | -0.0967 | -0.2145 | 0.0211 | 2.44e-04 | 0.4009 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| students | 500 | TabPFN vs GBDT | tabpfn | catboost | 0.0269 | -0.0300 | 0.0837 | 9.16e-04 | 0.3437 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| students | 500 | TabPFN vs DL | tabpfn | ft_transformer | 0.1236 | 0.0251 | 0.2220 | 2.44e-04 | 0.0679 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| students | 1000 | DL vs GBDT | ft_transformer | catboost | -0.0255 | -0.1063 | 0.0552 | 0.0603 | 1.0000 | không đủ bằng chứng |
| students | 1000 | TabPFN vs GBDT | tabpfn | catboost | 0.0316 | 0.0128 | 0.0504 | 2.44e-04 | 0.0113 | có ý nghĩa (vững) |
| students | 1000 | TabPFN vs DL | tabpfn | ft_transformer | 0.0571 | -0.0243 | 0.1386 | 2.44e-04 | 0.3036 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| students | 2000 | DL vs GBDT | ft_transformer | catboost | -0.0086 | -0.0437 | 0.0264 | 0.3028 | 1.0000 | không đủ bằng chứng |
| students | 2000 | TabPFN vs GBDT | tabpfn | catboost | 0.0207 | -0.0016 | 0.0429 | 9.16e-04 | 0.1990 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| students | 2000 | TabPFN vs DL | tabpfn | ft_transformer | 0.0293 | -0.0122 | 0.0708 | 0.0012 | 0.3036 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| students | full | DL vs GBDT | ft_transformer | catboost | -0.0138 | -0.0335 | 0.0059 | 0.0161 | 0.4665 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| students | full | TabPFN vs GBDT | tabpfn | catboost | 0.0127 | -0.0062 | 0.0315 | 0.0084 | 0.3437 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| students | full | TabPFN vs DL | tabpfn | ft_transformer | 0.0265 | 0.0055 | 0.0474 | 2.44e-04 | 0.0679 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |

## RQ3: thay đổi khoảng cách (mô hình - GBDT) giữa biến thể và "all"

| variant | model_a | model_b | gap_all | gap_variant | advantage_a | ci_low | ci_high | wilcoxon_p_holm | corrected_t_p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| numeric_only | ft_transformer | catboost | -0.0138 | 0.0093 | -0.0231 | -0.0501 | 0.0040 | 0.0201 | 0.5550 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| numeric_only | tabpfn | catboost | 0.0127 | 0.0176 | -0.0049 | -0.0250 | 0.0152 | 0.4822 | 1.0000 | không đủ bằng chứng |
| categorical_only | ft_transformer | catboost | -0.0138 | -0.0037 | -0.0101 | -0.0398 | 0.0196 | 0.5065 | 1.0000 | không đủ bằng chứng |
| categorical_only | tabpfn | catboost | 0.0127 | -0.0157 | 0.0283 | 0.0037 | 0.0529 | 0.0015 | 0.2159 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
| no_sem2 | ft_transformer | catboost | -0.0138 | 0.0040 | -0.0178 | -0.0456 | 0.0100 | 0.0754 | 0.9562 | không đủ bằng chứng |
| no_sem2 | tabpfn | catboost | 0.0127 | 0.0226 | -0.0099 | -0.0379 | 0.0181 | 0.5065 | 1.0000 | không đủ bằng chứng |
| no_sem | ft_transformer | catboost | -0.0138 | -0.0063 | -0.0075 | -0.0380 | 0.0230 | 0.5065 | 1.0000 | không đủ bằng chứng |
| no_sem | tabpfn | catboost | 0.0127 | -0.0075 | 0.0202 | -0.0027 | 0.0431 | 0.0060 | 0.5550 | không kết luận (chỉ Wilcoxon; có thể do CV chồng lặp) |
