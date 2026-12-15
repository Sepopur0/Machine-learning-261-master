## Biến thể đặc trưng

| model | all | categorical_only |
|---|---|---|
| catboost | 0.7034 ± 0.0135 | 0.4972 ± 0.0181 |
| ft_transformer | 0.6896 ± 0.0211 | 0.4935 ± 0.0239 |
| mlp | 0.6968 ± 0.0210 | 0.4893 ± 0.0284 |
| tabpfn | 0.7160 ± 0.0188 | 0.4815 ± 0.0173 |

Mức giảm so với baseline (drop>0: bỏ đặc trưng làm tệ đi):

| model | variant | baseline | metric | drop_vs_baseline | n_pairs | wilcoxon_p | win_rate_baseline | wilcoxon_p_holm |
|---|---|---|---|---|---|---|---|---|
| catboost | categorical_only | all | macro_f1 | 0.2062 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
| ft_transformer | categorical_only | all | macro_f1 | 0.1961 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
| mlp | categorical_only | all | macro_f1 | 0.2074 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
| tabpfn | categorical_only | all | macro_f1 | 0.2345 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
