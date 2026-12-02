# Nested CV results

- Outer: 5-fold KFold, inner: 3-fold KFold (shuffle, random_state=17)
- RandomizedSearchCV n_iter=20, metric: RMSE (lower is better)

## HistGradientBoostingRegressor

**Outer RMSE: 6.478 ± 0.038** (nested CV fit time 43.9 min)

| Fold | Outer RMSE | Inner RMSE | Best params |
|---|---|---|---|
| 1 | 6.446 | 6.625 | early_stopping=False, l2_regularization=10.1, learning_rate=0.06312, max_features=0.324, max_iter=1109, max_leaf_nodes=38, min_samples_leaf=10, iterations_used=1109 |
| 2 | 6.536 | 6.612 | early_stopping=False, l2_regularization=10.1, learning_rate=0.06312, max_features=0.324, max_iter=1109, max_leaf_nodes=38, min_samples_leaf=10, iterations_used=1109 |
| 3 | 6.430 | 6.611 | early_stopping=False, l2_regularization=10.1, learning_rate=0.06312, max_features=0.324, max_iter=1109, max_leaf_nodes=38, min_samples_leaf=10, iterations_used=1109 |
| 4 | 6.503 | 6.650 | early_stopping=False, l2_regularization=10.1, learning_rate=0.06312, max_features=0.324, max_iter=1109, max_leaf_nodes=38, min_samples_leaf=10, iterations_used=1109 |
| 5 | 6.474 | 6.619 | early_stopping=False, l2_regularization=10.1, learning_rate=0.06312, max_features=0.324, max_iter=1109, max_leaf_nodes=38, min_samples_leaf=10, iterations_used=1109 |

## RandomForestRegressor

**Outer RMSE: 6.889 ± 0.069** (nested CV fit time 23.2 min)

| Fold | Outer RMSE | Inner RMSE | Best params |
|---|---|---|---|
| 1 | 6.855 | 7.049 | max_features=0.3759, max_samples=0.7988, min_samples_leaf=2 |
| 2 | 6.903 | 7.020 | max_features=0.3759, max_samples=0.7988, min_samples_leaf=2 |
| 3 | 6.852 | 7.052 | max_features=0.3759, max_samples=0.7988, min_samples_leaf=2 |
| 4 | 7.016 | 7.038 | max_features=0.3759, max_samples=0.7988, min_samples_leaf=2 |
| 5 | 6.821 | 7.027 | max_features=0.3759, max_samples=0.7988, min_samples_leaf=2 |

## Final best params (search on all data)

| Model | Inner CV RMSE | Best params |
|---|---|---|
| HistGradientBoostingRegressor | 6.543 | early_stopping=False, l2_regularization=10.1, learning_rate=0.06312, max_features=0.324, max_iter=1109, max_leaf_nodes=38, min_samples_leaf=10, iterations_used=1109 |
| RandomForestRegressor | 6.952 | max_features=0.3759, max_samples=0.7988, min_samples_leaf=2 |
