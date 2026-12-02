# Final HistGradientBoostingRegressor search

- 5-fold KFold (shuffle, random_state=17), metric: RMSE (lower is better)
- RandomizedSearchCV n_iter=20, random_state=17, early_stopping=False (see train_2)
- Scores are on the same folds used to pick the params, so they are slightly optimistic

**Best CV RMSE: 6.2910** (baseline with current params: 6.3591)

| Param | Best value |
|---|---|
| l2_regularization | 20.12 |
| learning_rate | 0.03169 |
| max_features | 0.1397 |
| max_iter | 3198 |
| max_leaf_nodes | 63 |
| min_samples_leaf | 5 |

## Top 10 candidates

```
 rmse    std  fit_s  l2_regularization  learning_rate  max_features  max_iter  max_leaf_nodes  min_samples_leaf
6.291 0.1426  871.8              20.12        0.03169        0.1397      3198              63                 5
6.305 0.1608   1077              5.269        0.02794        0.2867      4095              50                 7
6.319 0.1526   1306              48.94        0.02314        0.3942      4230              53                10
6.321 0.1692  834.6              6.807        0.02446        0.2889      4220              34                 7
6.328 0.1495   1182              12.09        0.03252        0.1575      4465              46                14
6.328 0.1506   1062              42.97        0.02614        0.1596      3550              51                 3
6.332 0.1439  789.2              36.03        0.03864        0.3231      2645              49                10
6.333  0.148   1724              26.11        0.03458        0.2451      4937              62                 7
6.333 0.1721  848.6              8.188        0.02772         0.393      4102              38                10
6.334 0.1561    738              12.68        0.03853        0.1248      4220              30                14
```
