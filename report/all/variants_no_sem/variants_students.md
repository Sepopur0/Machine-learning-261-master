## Biến thể đặc trưng

| model | all | no_sem |
|---|---|---|
| catboost | 0.7034 ± 0.0135 | 0.5219 ± 0.0133 |
| ft_transformer | 0.6896 ± 0.0211 | 0.5156 ± 0.0283 |
| mlp | 0.6968 ± 0.0210 | 0.5161 ± 0.0131 |
| tabpfn | 0.7160 ± 0.0188 | 0.5143 ± 0.0158 |

Mức giảm so với baseline (drop>0: bỏ đặc trưng làm tệ đi):

| model | variant | baseline | metric | drop_vs_baseline | n_pairs | wilcoxon_p | win_rate_baseline | wilcoxon_p_holm |
|---|---|---|---|---|---|---|---|---|
| catboost | no_sem | all | macro_f1 | 0.1815 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
| ft_transformer | no_sem | all | macro_f1 | 0.1740 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
| mlp | no_sem | all | macro_f1 | 0.1807 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
| tabpfn | no_sem | all | macro_f1 | 0.2017 | 15 | 6.10e-05 | 1.0000 | 2.44e-04 |
