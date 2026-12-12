# MLflow run log
Exported from the MLflow tracking store written by `python -m src.models.train` (experiment `purchase-intent-xai`, tracking URI `sqlite:///mlflow.db`). 19 runs in total: 18 benchmark runs (6 models x 3 imbalance strategies, 5-fold CV on the training set) and 1 final run (selected model, test metrics, registered model).
## How to open the live MLflow UI
```bash
python -m src.models.train                                  # writes mlflow.db
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000
```
## Registered model
- **purchase-intent-classifier** - latest version(s): v1

## Final run (selected model)
- Run name: `final-model`
- Model: **catboost**, imbalance strategy: **none**
- Decision threshold: **0.14**

| Test metric (held-out) | Value |
|---|---|
| accuracy | 0.8875 |
| recall | 0.9523 |
| threshold | 0.1400 |
| f1 | 0.7267 |
| roc_auc | 0.9723 |
| precision | 0.5876 |
| pr_auc | 0.8626 |

## Benchmark runs (5-fold CV on training set)
| Run | Model | Strategy | PR-AUC | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|---|
| catboost-none | catboost | none | 0.844 | 0.967 | 0.753 | 0.779 | 0.765 |
| catboost-class_weight | catboost | class_weight | 0.843 | 0.967 | 0.883 | 0.648 | 0.747 |
| xgboost-none | xgboost | none | 0.843 | 0.967 | 0.746 | 0.764 | 0.755 |
| xgboost-class_weight | xgboost | class_weight | 0.841 | 0.966 | 0.896 | 0.628 | 0.739 |
| lightgbm-class_weight | lightgbm | class_weight | 0.836 | 0.965 | 0.820 | 0.685 | 0.746 |
| lightgbm-none | lightgbm | none | 0.835 | 0.965 | 0.740 | 0.764 | 0.752 |
| catboost-smote | catboost | smote | 0.833 | 0.966 | 0.807 | 0.731 | 0.767 |
| lightgbm-smote | lightgbm | smote | 0.831 | 0.965 | 0.771 | 0.740 | 0.755 |
| logistic_regression-none | logistic_regression | none | 0.831 | 0.965 | 0.736 | 0.778 | 0.756 |
| xgboost-smote | xgboost | smote | 0.830 | 0.965 | 0.810 | 0.722 | 0.763 |
| random_forest-none | random_forest | none | 0.829 | 0.957 | 0.612 | 0.839 | 0.708 |
| logistic_regression-class_weight | logistic_regression | class_weight | 0.822 | 0.964 | 0.925 | 0.594 | 0.724 |
| logistic_regression-smote | logistic_regression | smote | 0.821 | 0.964 | 0.916 | 0.622 | 0.741 |
| random_forest-class_weight | random_forest | class_weight | 0.820 | 0.960 | 0.831 | 0.678 | 0.747 |
| random_forest-smote | random_forest | smote | 0.813 | 0.959 | 0.832 | 0.683 | 0.750 |
| decision_tree-none | decision_tree | none | 0.812 | 0.963 | 0.759 | 0.765 | 0.762 |
| decision_tree-class_weight | decision_tree | class_weight | 0.794 | 0.960 | 0.924 | 0.582 | 0.714 |
| decision_tree-smote | decision_tree | smote | 0.780 | 0.961 | 0.909 | 0.598 | 0.721 |

Full machine-readable log: [`reports/mlflow_runs.csv`](../reports/mlflow_runs.csv).
