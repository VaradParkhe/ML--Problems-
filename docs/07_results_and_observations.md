# 7. Results and Observations

## 7.1 Model comparison

Mean scores from stratified 5-fold cross-validation:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression V1 | 0.8316 | 0.7929 | 0.7600 | 0.7754 | 0.8701 |
| Logistic Regression V2 | 0.8238 | 0.7811 | 0.7512 | 0.7651 | 0.8699 |
| Logistic Regression V3 | 0.8283 | 0.7873 | 0.7571 | 0.7711 | 0.8713 |
| Initial Random Forest | 0.8283 | 0.8024 | 0.7337 | 0.7657 | 0.8669 |
| Tuned Random Forest | **0.8384** | **0.8280** | 0.7309 | **0.7757** | **0.8796** |

## 7.2 Selected candidate

The tuned Random Forest was selected because it produced the highest mean ROC-AUC (0.8796) among the evaluated experiments. It also achieved the highest mean accuracy and precision in this comparison.

The model's recall was lower than the Logistic Regression V3 result. Model selection therefore reflects the chosen primary metric (ROC-AUC), not dominance on every metric.

## 7.3 Final model configuration

```python
RandomForestClassifier(
    n_estimators=700,
    max_depth=None,
    min_samples_split=15,
    min_samples_leaf=1,
    max_features="log2",
    class_weight=None,
    random_state=42,
    n_jobs=-1
)
```

The selected pipeline was fitted on all 891 labeled training rows before predicting the 418 competition test rows.

## 7.4 Submission file checks

The generated submission file passed the following checks:
- File exists.
- Shape is `(418, 2)`.
- Columns are `PassengerId` and `Survived`.
- Predictions are integer binary values.

## 7.5 Interpretation and limitations

- Cross-validation metrics are estimates and may vary with different folds.
- Hyperparameter tuning on the same folds can lead to optimistic selection scores.
- Some feature groups are correlated or overlapping.
- Rare categories can have unstable estimated effects.
- The model's feature associations should not be interpreted causally.

## 7.6 Kaggle leaderboard result

**Public score:** Add the score shown by Kaggle after submitting the prediction file.

**Submission date:** Add the actual date of submission.

Do not add a score until it is visible on the Kaggle competition submission page.
