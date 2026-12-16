## Biến thể đặc trưng

| model | all | no_sem2 |
|---|---|---|
| catboost | 0.7034 ± 0.0135 | 0.6551 ± 0.0173 |
| ft_transformer | 0.6896 ± 0.0211 | 0.6591 ± 0.0188 |
| mlp | 0.6968 ± 0.0210 | 0.6492 ± 0.0162 |
| tabpfn | 0.7160 ± 0.0188 | 0.6776 ± 0.0204 |

Mức giảm so với baseline (drop>0: bỏ đặc trưng làm tệ đi):

| model | variant | baseline | metric | drop_vs_baseline | n_pairs | wilcoxon_p | win_rate_baseline | wilcoxon_p_holm |
|---|---|---|---|---|---|---|---|---|
| catboost | no_sem2 | all | macro_f1 | 0.0483 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
| ft_transformer | no_sem2 | all | macro_f1 | 0.0305 | 15 | 3.05e-04 | 0.9333 | 3.05e-04 |
| mlp | no_sem2 | all | macro_f1 | 0.0476 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
| tabpfn | no_sem2 | all | macro_f1 | 0.0384 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
