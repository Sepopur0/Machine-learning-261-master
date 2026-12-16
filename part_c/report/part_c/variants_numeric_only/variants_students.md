## Biến thể đặc trưng

| model | all | numeric_only |
|---|---|---|
| catboost | 0.7034 ± 0.0135 | 0.6560 ± 0.0144 |
| ft_transformer | 0.6896 ± 0.0211 | 0.6652 ± 0.0134 |
| mlp | 0.6968 ± 0.0210 | 0.6480 ± 0.0150 |
| tabpfn | 0.7160 ± 0.0188 | 0.6735 ± 0.0152 |

Mức giảm so với baseline (drop>0: bỏ đặc trưng làm tệ đi):

| model | variant | baseline | metric | drop_vs_baseline | n_pairs | wilcoxon_p | win_rate_baseline | wilcoxon_p_holm |
|---|---|---|---|---|---|---|---|---|
| catboost | numeric_only | all | macro_f1 | 0.0474 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
| ft_transformer | numeric_only | all | macro_f1 | 0.0244 | 15 | 0.0015 | 0.8000 | 0.0015 |
| mlp | numeric_only | all | macro_f1 | 0.0488 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
| tabpfn | numeric_only | all | macro_f1 | 0.0425 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
