# Employee Attrition Prediction using Ensemble Techniques

## Problem statement
Employee turnover is costly. This project predicts which employees are likely to leave, so managers can act early.

## Dataset
`data/HR_Employee_Attrition.csv`: 1,470 employees and 35 columns, with no missing values. About 16% left. `EmployeeCount`, `EmployeeNumber`, `StandardHours` and `Over18` are dropped.

## Workflow
```mermaid
flowchart TD
    A[Load data] --> B[EDA]
    B --> C[75/25 stratified split]
    C --> D[Encoding and scaling]
    D --> E[Tune 5 models, SMOTE inside each fold]
    E --> F[Simple stacking]
    F --> G[Nested stacking]
    G --> H[Select by cross-validation]
    H --> I[Threshold and test evaluation]
```

## Models
- **Benchmarks:** Gradient Boosting (primary), Random Forest, AdaBoost, XGBoost, LightGBM
- **Simple stacking:** RF, GB, LightGBM and XGBoost, then Logistic Regression
- **Nested stacking:** the simple stack plus the original features, then an SVM

## Test results (threshold 0.5)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **AdaBoost** | 0.867 | 0.596 | 0.525 | 0.559 | 0.844 |
| Simple Stacking | 0.872 | 0.800 | 0.271 | 0.405 | 0.817 |
| Gradient Boosting | 0.870 | 0.690 | 0.339 | 0.455 | 0.813 |
| XGBoost | 0.870 | 0.704 | 0.322 | 0.442 | 0.808 |
| Random Forest | 0.870 | 0.739 | 0.288 | 0.415 | 0.796 |
| LightGBM | 0.880 | 0.826 | 0.322 | 0.463 | 0.789 |
| Nested Stacking | 0.845 | 0.523 | 0.390 | 0.447 | 0.772 |

AdaBoost is selected because it has the highest cross-validated ROC-AUC on the training data. Gradient Boosting with a 0.26 threshold reaches 63% recall at 46% precision.

![ROC curves](images/roc_curves.png)
![Feature importance](images/feature_importance.png)

## How to run
```bash
pip install -r requirements.txt
jupyter notebook employee_attrition_ensemble.ipynb
```
The first run takes a while because of grid search and stacking. Results are cached in `.cache/`, so later runs are quick.

## Limitations
The test set has only 59 leavers, so small differences between models may be chance.

## Tech stack
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, XGBoost, LightGBM, Jupyter
