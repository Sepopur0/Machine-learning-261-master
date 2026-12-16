# Phân tích bổ sung phần C

## 1. Mô hình tốt nhất theo nhóm (post-hoc), full

| dataset | metric | model_a | model_b | advantage_a | ci_low | ci_high | wilcoxon_p | wilcoxon_p_holm | corrected_t_p | corrected_t_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| credit_g | roc_auc | mlp | xgboost | -0.0068 | -0.0352 | 0.0216 | 0.3028 | 0.9084 | 0.6168 | 1.0000 |
| credit_g | roc_auc | tabpfn | xgboost | 2.54e-04 | -0.0179 | 0.0184 | 0.9341 | 0.9341 | 0.9765 | 1.0000 |
| credit_g | roc_auc | tabpfn | mlp | 0.0070 | -0.0223 | 0.0364 | 0.3303 | 0.9084 | 0.6152 | 1.0000 |
| house_sales | rmse | ft_transformer | lightgbm | -0.0076 | -0.0098 | -0.0053 | 0.0020 | 0.0059 | 3.83e-05 | 7.65e-05 |
| house_sales | rmse | tabpfn | lightgbm | -0.0114 | -0.0132 | -0.0095 | 0.0020 | 0.0059 | 2.27e-07 | 6.81e-07 |
| house_sales | rmse | tabpfn | ft_transformer | -0.0038 | -0.0066 | -0.0011 | 0.0020 | 0.0059 | 0.0111 | 0.0111 |
| students | macro_f1 | resnet | xgboost | -0.0071 | -0.0244 | 0.0102 | 0.0946 | 0.0958 | 0.3918 | 0.5774 |
| students | macro_f1 | tabpfn | xgboost | 0.0084 | -0.0079 | 0.0246 | 0.0479 | 0.0958 | 0.2887 | 0.5774 |
| students | macro_f1 | tabpfn | resnet | 0.0155 | -9.16e-04 | 0.0319 | 3.05e-04 | 9.16e-04 | 0.0624 | 0.1871 |

## 2. Gap DL - GBDT theo kích thước, credit_g (chỉ mô hình có ở mọi mức: catboost, ft_transformer, lightgbm, mlp, resnet, tabpfn, xgboost)

| dataset | metric | train_size | n_train | best_dl | best_gbdt | dl_mean | gbdt_mean | dl_advantage | dl_advantage_pct | tabpfn_advantage | tabpfn_advantage_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| credit_g | roc_auc | 100 | 100.0000 | resnet | xgboost | 0.6929 | 0.6858 | 0.0071 | 1.0398 | 0.0322 | 4.6920 |
| credit_g | roc_auc | 200 | 200.0000 | mlp | xgboost | 0.7245 | 0.7396 | -0.0151 | -2.0372 | 0.0038 | 0.5135 |
| credit_g | roc_auc | 500 | 500.0000 | mlp | xgboost | 0.7531 | 0.7687 | -0.0157 | -2.0359 | 0.0034 | 0.4398 |
| credit_g | roc_auc | full | 800.0000 | mlp | xgboost | 0.7820 | 0.7888 | -0.0068 | -0.8593 | 2.54e-04 | 0.0322 |

## 2. Gap DL - GBDT theo kích thước, house_sales (chỉ mô hình có ở mọi mức: catboost, ensemble_mean__catboost+ft_transformer+mlp_ple, ensemble_weighted__catboost+ft_transformer+mlp_ple, ft_transformer, lightgbm, mlp, mlp_ple, resnet, tabpfn, xgboost)

| dataset | metric | train_size | n_train | best_dl | best_gbdt | dl_mean | gbdt_mean | dl_advantage | dl_advantage_pct | tabpfn_advantage | tabpfn_advantage_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| house_sales | rmse | 1000 | 1000.0000 | ft_transformer | catboost | 0.2151 | 0.2079 | -0.0072 | -3.4476 | 0.0270 | 12.9960 |
| house_sales | rmse | 2000 | 2000.0000 | ft_transformer | xgboost | 0.1974 | 0.1953 | -0.0022 | -1.1178 | 0.0177 | 9.0442 |
| house_sales | rmse | 5000 | 5000.0000 | ft_transformer | xgboost | 0.1845 | 0.1784 | -0.0061 | -3.4147 | 8.88e-04 | 0.4977 |
| house_sales | rmse | 10000 | 10000.0000 | ft_transformer | xgboost | 0.1766 | 0.1715 | -0.0051 | -2.9480 | -0.0062 | -3.6184 |
| house_sales | rmse | full | 17290.4000 | ft_transformer | lightgbm | 0.1738 | 0.1662 | -0.0076 | -4.5444 | -0.0114 | -6.8506 |

## 2. Gap DL - GBDT theo kích thước, students (chỉ mô hình có ở mọi mức: catboost, ft_transformer, lightgbm, mlp, tabpfn)

| dataset | metric | train_size | n_train | best_dl | best_gbdt | dl_mean | gbdt_mean | dl_advantage | dl_advantage_pct | tabpfn_advantage | tabpfn_advantage_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| students | macro_f1 | 500 | 500.0000 | mlp | lightgbm | 0.5799 | 0.6356 | -0.0557 | -8.7617 | 0.0266 | 4.1822 |
| students | macro_f1 | 1000 | 1000.0000 | ft_transformer | lightgbm | 0.6349 | 0.6644 | -0.0295 | -4.4402 | 0.0276 | 4.1606 |
| students | macro_f1 | 2000 | 2000.0000 | ft_transformer | lightgbm | 0.6762 | 0.6928 | -0.0166 | -2.3901 | 0.0127 | 1.8394 |
| students | macro_f1 | full | 3539.2000 | mlp | lightgbm | 0.6968 | 0.7060 | -0.0092 | -1.3064 | 0.0101 | 1.4237 |

## 3. RQ3: mô hình so với CatBoost trong từng biến thể đặc trưng (advantage > 0: mô hình tốt hơn CatBoost)

| variant | model | vs | n_pairs | mean_model | mean_ref | advantage | ci_low | ci_high | wilcoxon_p | corrected_t_p | wilcoxon_p_holm | corrected_t_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | tabpfn | catboost | 15 | 0.7160 | 0.7034 | 0.0127 | -0.0182 | 0.0436 | 0.0084 | 0.3943 | 0.0167 | 1.0000 |
| all | ft_transformer | catboost | 15 | 0.6896 | 0.7034 | -0.0138 | -0.0461 | 0.0185 | 0.0054 | 0.3750 | 0.0161 | 1.0000 |
| all | mlp | catboost | 15 | 0.6968 | 0.7034 | -0.0066 | -0.0442 | 0.0309 | 0.2524 | 0.7113 | 0.2524 | 1.0000 |
| numeric_only | tabpfn | catboost | 15 | 0.6735 | 0.6560 | 0.0176 | -0.0032 | 0.0384 | 1.22e-04 | 0.0905 | 3.66e-04 | 0.2716 |
| numeric_only | ft_transformer | catboost | 15 | 0.6652 | 0.6560 | 0.0093 | -0.0239 | 0.0424 | 0.0215 | 0.5591 | 0.0431 | 1.0000 |
| numeric_only | mlp | catboost | 15 | 0.6480 | 0.6560 | -0.0079 | -0.0382 | 0.0223 | 0.0946 | 0.5821 | 0.0946 | 1.0000 |
| categorical_only | tabpfn | catboost | 15 | 0.4815 | 0.4972 | -0.0157 | -0.0549 | 0.0236 | 0.0125 | 0.4063 | 0.0374 | 1.0000 |
| categorical_only | ft_transformer | catboost | 15 | 0.4935 | 0.4972 | -0.0037 | -0.0536 | 0.0462 | 0.5995 | 0.8747 | 0.5995 | 1.0000 |
| categorical_only | mlp | catboost | 15 | 0.4893 | 0.4972 | -0.0079 | -0.0455 | 0.0298 | 0.1876 | 0.6606 | 0.3752 | 1.0000 |
| no_sem2 | tabpfn | catboost | 15 | 0.6776 | 0.6551 | 0.0226 | -0.0207 | 0.0658 | 0.0012 | 0.2823 | 0.0035 | 0.8468 |
| no_sem2 | ft_transformer | catboost | 15 | 0.6591 | 0.6551 | 0.0040 | -0.0331 | 0.0411 | 0.5614 | 0.8208 | 0.5614 | 1.0000 |
| no_sem2 | mlp | catboost | 15 | 0.6492 | 0.6551 | -0.0059 | -0.0407 | 0.0290 | 0.2524 | 0.7240 | 0.5048 | 1.0000 |
| no_sem | tabpfn | catboost | 15 | 0.5143 | 0.5219 | -0.0075 | -0.0363 | 0.0212 | 0.1070 | 0.5839 | 0.3210 | 1.0000 |
| no_sem | ft_transformer | catboost | 15 | 0.5156 | 0.5219 | -0.0063 | -0.0621 | 0.0495 | 0.6387 | 0.8126 | 0.6387 | 1.0000 |
| no_sem | mlp | catboost | 15 | 0.5161 | 0.5219 | -0.0058 | -0.0398 | 0.0283 | 0.2078 | 0.7224 | 0.4155 | 1.0000 |

Gap có đổi so với biến thể "all" không (gap_change > 0: lợi thế so với CatBoost tăng khi bỏ đặc trưng):

| variant | model | vs | gap_all | gap_variant | gap_change | ci_low | ci_high | wilcoxon_p | corrected_t_p | wilcoxon_p_holm | corrected_t_p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| numeric_only | tabpfn | catboost | 0.0127 | 0.0176 | -0.0049 | -0.0379 | 0.0280 | 0.1205 | 0.7528 | 0.9644 | 1.0000 |
| numeric_only | ft_transformer | catboost | -0.0138 | 0.0093 | -0.0231 | -0.0673 | 0.0212 | 0.0034 | 0.2828 | 0.0336 | 1.0000 |
| numeric_only | mlp | catboost | -0.0066 | -0.0079 | 0.0013 | -0.0445 | 0.0471 | 0.8469 | 0.9512 | 1.0000 | 1.0000 |
| categorical_only | tabpfn | catboost | 0.0127 | -0.0157 | 0.0283 | -0.0120 | 0.0686 | 1.83e-04 | 0.1539 | 0.0022 | 1.0000 |
| categorical_only | ft_transformer | catboost | -0.0138 | -0.0037 | -0.0101 | -0.0587 | 0.0386 | 0.1688 | 0.6640 | 1.0000 | 1.0000 |
| categorical_only | mlp | catboost | -0.0066 | -0.0079 | 0.0013 | -0.0434 | 0.0459 | 0.9341 | 0.9525 | 1.0000 | 1.0000 |
| no_sem2 | tabpfn | catboost | 0.0127 | 0.0226 | -0.0099 | -0.0558 | 0.0360 | 0.1876 | 0.6510 | 1.0000 | 1.0000 |
| no_sem2 | ft_transformer | catboost | -0.0138 | 0.0040 | -0.0178 | -0.0633 | 0.0277 | 0.0151 | 0.4160 | 0.1357 | 1.0000 |
| no_sem2 | mlp | catboost | -0.0066 | -0.0059 | -7.61e-04 | -0.0483 | 0.0467 | 0.9341 | 0.9731 | 1.0000 | 1.0000 |
| no_sem | tabpfn | catboost | 0.0127 | -0.0075 | 0.0202 | -0.0173 | 0.0577 | 8.54e-04 | 0.2674 | 0.0094 | 1.0000 |
| no_sem | ft_transformer | catboost | -0.0138 | -0.0063 | -0.0075 | -0.0575 | 0.0425 | 0.3894 | 0.7519 | 1.0000 | 1.0000 |
| no_sem | mlp | catboost | -0.0066 | -0.0058 | -8.62e-04 | -0.0448 | 0.0431 | 0.8040 | 0.9671 | 1.0000 | 1.0000 |
