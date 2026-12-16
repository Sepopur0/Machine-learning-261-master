# Kết quả tổng hợp (phần C)

Quy ước: mean ± sample std (ddof=1) qua các lượt; "advantage" > 0 nghĩa là mô hình A tốt hơn B.

## credit_g — metric chính: roc_auc

| display | mean ± std | count |
|---|---|---|
| TabPFN v2 | 0.7891 ± 0.0440 | 15 |
| XGBoost | 0.7888 ± 0.0340 | 15 |
| MLP | 0.7820 ± 0.0411 | 15 |
| CatBoost | 0.7809 ± 0.0349 | 15 |
| LightGBM | 0.7777 ± 0.0329 | 15 |
| ResNet | 0.7734 ± 0.0428 | 15 |
| FT-Transformer | 0.7730 ± 0.0401 | 15 |

Kiểm định cặp (full):

| model_a | model_b | n_pairs | advantage_a | ci_low | ci_high | win_rate_a | wilcoxon_p | wilcoxon_p_holm | corrected_t_p | corrected_t_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| catboost | xgboost | 15 | -0.0079 | -0.0286 | 0.0129 | 0.2667 | 0.1514 | 0.9476 | 0.4299 | 1.0000 |
| catboost | lightgbm | 15 | 0.0033 | -0.0199 | 0.0264 | 0.5333 | 0.4212 | 1.0000 | 0.7665 | 1.0000 |
| catboost | mlp | 15 | -0.0011 | -0.0389 | 0.0367 | 0.4667 | 0.9341 | 1.0000 | 0.9518 | 1.0000 |
| catboost | resnet | 15 | 0.0076 | -0.0291 | 0.0442 | 0.5333 | 0.4212 | 1.0000 | 0.6640 | 1.0000 |
| catboost | ft_transformer | 15 | 0.0079 | -0.0309 | 0.0467 | 0.5333 | 0.5614 | 1.0000 | 0.6681 | 1.0000 |
| catboost | tabpfn | 15 | -0.0081 | -0.0324 | 0.0162 | 0.4000 | 0.2078 | 1.0000 | 0.4856 | 1.0000 |
| mlp | resnet | 15 | 0.0087 | -0.0146 | 0.0319 | 0.6667 | 0.1354 | 0.9476 | 0.4368 | 1.0000 |
| mlp | ft_transformer | 15 | 0.0090 | -0.0112 | 0.0292 | 0.6667 | 0.0649 | 0.5188 | 0.3543 | 1.0000 |

DL tốt nhất vs GBDT tốt nhất theo kích thước dữ liệu:

| dataset | metric | train_size | n_train | best_dl | best_gbdt | dl_mean | gbdt_mean | dl_advantage | dl_advantage_pct | tabpfn_advantage | tabpfn_advantage_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| credit_g | roc_auc | 100 | 100.0000 | resnet | xgboost | 0.6929 | 0.6858 | 0.0071 | 1.0398 | 0.0322 | 4.6920 |
| credit_g | roc_auc | 200 | 200.0000 | mlp | xgboost | 0.7245 | 0.7396 | -0.0151 | -2.0372 | 0.0038 | 0.5135 |
| credit_g | roc_auc | 500 | 500.0000 | mlp | xgboost | 0.7531 | 0.7687 | -0.0157 | -2.0359 | 0.0034 | 0.4398 |
| credit_g | roc_auc | full | 800.0000 | mlp | xgboost | 0.7820 | 0.7888 | -0.0068 | -0.8593 | 2.54e-04 | 0.0322 |

## house_sales — metric chính: rmse

| display | mean ± std | count |
|---|---|---|
| LightGBM | 0.1662 ± 0.0036 | 10 |
| Ensemble (validation weights) | 0.1665 ± 0.0032 | 10 |
| Ensemble (equal weights) | 0.1670 ± 0.0031 | 10 |
| XGBoost | 0.1674 ± 0.0033 | 10 |
| MLP + PLE | 0.1696 ± 0.0031 | 10 |
| TabPFN v2 bagging | 0.1715 ± 0.0037 | 10 |
| FT-Transformer | 0.1738 ± 0.0043 | 10 |
| CatBoost | 0.1746 ± 0.0064 | 10 |
| ResNet | 0.1763 ± 0.0038 | 10 |
| TabPFN v2 | 0.1776 ± 0.0043 | 10 |
| MLP | 0.1797 ± 0.0037 | 10 |

Kiểm định cặp (full):

| model_a | model_b | n_pairs | advantage_a | ci_low | ci_high | win_rate_a | wilcoxon_p | wilcoxon_p_holm | corrected_t_p | corrected_t_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| catboost | xgboost | 10 | -0.0072 | -0.0165 | 0.0021 | 0.1000 | 0.0039 | 0.0195 | 0.1148 | 0.5738 |
| catboost | lightgbm | 10 | -0.0083 | -0.0175 | 9.09e-04 | 0.0000 | 0.0020 | 0.0156 | 0.0719 | 0.4311 |
| catboost | mlp | 10 | 0.0051 | -0.0042 | 0.0145 | 0.7000 | 0.0273 | 0.1094 | 0.2469 | 0.9877 |
| catboost | resnet | 10 | 0.0017 | -0.0083 | 0.0117 | 0.7000 | 0.5566 | 1.0000 | 0.7051 | 1.0000 |
| catboost | ft_transformer | 10 | -7.65e-04 | -0.0107 | 0.0092 | 0.6000 | 1.0000 | 1.0000 | 0.8653 | 1.0000 |
| catboost | tabpfn | 10 | 0.0031 | -0.0066 | 0.0128 | 0.7000 | 0.2324 | 0.6973 | 0.4929 | 1.0000 |
| mlp | resnet | 10 | -0.0034 | -0.0056 | -0.0012 | 0.0000 | 0.0020 | 0.0156 | 0.0068 | 0.0479 |
| mlp | ft_transformer | 10 | -0.0059 | -0.0086 | -0.0032 | 0.0000 | 0.0020 | 0.0156 | 7.53e-04 | 0.0060 |

DL tốt nhất vs GBDT tốt nhất theo kích thước dữ liệu:

| dataset | metric | train_size | n_train | best_dl | best_gbdt | dl_mean | gbdt_mean | dl_advantage | dl_advantage_pct | tabpfn_advantage | tabpfn_advantage_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| house_sales | rmse | 1000 | 1000.0000 | ft_transformer | catboost | 0.2151 | 0.2079 | -0.0072 | -3.4476 | 0.0270 | 12.9960 |
| house_sales | rmse | 2000 | 2000.0000 | ft_transformer | xgboost | 0.1974 | 0.1953 | -0.0022 | -1.1178 | 0.0177 | 9.0442 |
| house_sales | rmse | 5000 | 5000.0000 | ft_transformer | xgboost | 0.1845 | 0.1784 | -0.0061 | -3.4147 | 8.88e-04 | 0.4977 |
| house_sales | rmse | 10000 | 10000.0000 | ft_transformer | xgboost | 0.1766 | 0.1715 | -0.0051 | -2.9480 | -0.0062 | -3.6184 |
| house_sales | rmse | full | 17290.4000 | ft_transformer | lightgbm | 0.1738 | 0.1662 | -0.0076 | -4.5444 | -0.0114 | -6.8506 |

## students — metric chính: macro_f1

| display | mean ± std | count |
|---|---|---|
| TabPFN v2 | 0.7160 ± 0.0188 | 15 |
| XGBoost | 0.7077 ± 0.0182 | 15 |
| LightGBM | 0.7060 ± 0.0203 | 15 |
| CatBoost | 0.7034 ± 0.0135 | 15 |
| ResNet | 0.7005 ± 0.0138 | 15 |
| MLP | 0.6968 ± 0.0210 | 15 |
| FT-Transformer | 0.6896 ± 0.0211 | 15 |

Kiểm định cặp (full):

| model_a | model_b | n_pairs | advantage_a | ci_low | ci_high | win_rate_a | wilcoxon_p | wilcoxon_p_holm | corrected_t_p | corrected_t_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| catboost | xgboost | 15 | -0.0043 | -0.0178 | 0.0093 | 0.3333 | 0.1876 | 0.9381 | 0.5077 | 1.0000 |
| catboost | lightgbm | 15 | -0.0026 | -0.0219 | 0.0167 | 0.4000 | 0.3894 | 1.0000 | 0.7763 | 1.0000 |
| catboost | mlp | 15 | 0.0066 | -0.0163 | 0.0295 | 0.6000 | 0.2524 | 1.0000 | 0.5459 | 1.0000 |
| catboost | resnet | 15 | 0.0028 | -0.0143 | 0.0199 | 0.5333 | 0.5245 | 1.0000 | 0.7282 | 1.0000 |
| catboost | ft_transformer | 15 | 0.0138 | -0.0059 | 0.0335 | 0.8000 | 0.0054 | 0.0430 | 0.1555 | 1.0000 |
| catboost | tabpfn | 15 | -0.0127 | -0.0315 | 0.0062 | 0.2000 | 0.0084 | 0.0585 | 0.1718 | 1.0000 |
| mlp | resnet | 15 | -0.0038 | -0.0240 | 0.0164 | 0.4667 | 0.5614 | 1.0000 | 0.6938 | 1.0000 |
| mlp | ft_transformer | 15 | 0.0072 | -0.0209 | 0.0353 | 0.7333 | 0.1070 | 0.6420 | 0.5915 | 1.0000 |

DL tốt nhất vs GBDT tốt nhất theo kích thước dữ liệu:

| dataset | metric | train_size | n_train | best_dl | best_gbdt | dl_mean | gbdt_mean | dl_advantage | dl_advantage_pct | tabpfn_advantage | tabpfn_advantage_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| students | macro_f1 | 500 | 500.0000 | mlp | lightgbm | 0.5799 | 0.6356 | -0.0557 | -8.7617 | 0.0266 | 4.1822 |
| students | macro_f1 | 1000 | 1000.0000 | ft_transformer | lightgbm | 0.6349 | 0.6644 | -0.0295 | -4.4402 | 0.0276 | 4.1606 |
| students | macro_f1 | 2000 | 2000.0000 | ft_transformer | lightgbm | 0.6762 | 0.6928 | -0.0166 | -2.3901 | 0.0127 | 1.8394 |
| students | macro_f1 | full | 3539.2000 | resnet | xgboost | 0.7005 | 0.7077 | -0.0071 | -1.0063 | 0.0084 | 1.1822 |

## Hạng trung bình qua các dataset (chỉ mô tả; 3 dataset không đủ cho Friedman/Nemenyi)

| model | credit_g | house_sales | students | average_rank |
|---|---|---|---|---|
| xgboost | 2.0000 | 2.0000 | 2.0000 | 2.0000 |
| tabpfn | 1.0000 | 6.0000 | 1.0000 | 2.6667 |
| lightgbm | 5.0000 | 1.0000 | 3.0000 | 3.0000 |
| catboost | 4.0000 | 4.0000 | 4.0000 | 4.0000 |
| resnet | 6.0000 | 5.0000 | 5.0000 | 5.3333 |
| mlp | 3.0000 | 7.0000 | 6.0000 | 5.3333 |
| ft_transformer | 7.0000 | 3.0000 | 7.0000 | 5.6667 |
