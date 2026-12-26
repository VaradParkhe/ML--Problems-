# 6. Modeling and Validation

## 6.1 Initial holdout baseline

The first Logistic Regression model used an 80/20 stratified split:

```python
train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

The preprocessing and classifier were combined into a scikit-learn `Pipeline`, ensuring imputers and encoders were fitted on the training partition.

## 6.2 Logistic Regression baseline

The baseline achieved:
- Accuracy: 0.8380
- Precision: 0.8030
- Recall: 0.7681
- F1-score: 0.7852
- ROC-AUC: 0.8740

A most-frequent dummy baseline achieved 0.6145 accuracy on the same validation split.

## 6.3 Cross-validation setup

Model comparisons used stratified 5-fold cross-validation:

```python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

The evaluated metrics were accuracy, precision, recall, F1-score, and ROC-AUC.

## 6.4 Logistic Regression feature experiments

Three feature configurations were evaluated:
- **V1:** Removed ticket group size and ticket group but retained fare per person.
- **V2:** Also removed the raw extracted `Title`, retaining `Title_Grouped`.
- **V3:** Removed ticket group size, ticket group, fare per person, and raw `Title`; retained `Title_Grouped`.

Mean cross-validation results:

| Experiment | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| V1 | 0.8316 | 0.7929 | 0.7600 | 0.7754 | 0.8701 |
| V2 | 0.8238 | 0.7811 | 0.7512 | 0.7651 | 0.8699 |
| V3 | 0.8283 | 0.7873 | 0.7571 | 0.7711 | 0.8713 |

V3 was selected as a cleaner feature set for the subsequent model comparison. V1 had slightly higher accuracy, precision, and F1, while V3 had the highest ROC-AUC among these Logistic Regression variants.

## 6.5 Initial Random Forest

A Random Forest was trained with the V3 preprocessing and feature set. Its initial cross-validation mean scores were:

| Metric | Mean |
|---|---:|
| Accuracy | 0.8283 |
| Precision | 0.8024 |
| Recall | 0.7337 |
| F1-score | 0.7657 |
| ROC-AUC | 0.8669 |

## 6.6 Hyperparameter tuning

`RandomizedSearchCV` was used with 30 sampled parameter combinations, stratified 5-fold cross-validation, and ROC-AUC scoring.

Search space included:
- `n_estimators`: 200, 300, 500, 700
- `max_depth`: 3, 4, 5, 6, 8, 10, or `None`
- `min_samples_split`: 2, 5, 10, 15
- `min_samples_leaf`: 1, 2, 4, 6
- `max_features`: `sqrt`, `log2`, or `None`
- `class_weight`: `None` or `balanced`

Selected parameters:

```python
{
    "n_estimators": 700,
    "max_depth": None,
    "min_samples_split": 15,
    "min_samples_leaf": 1,
    "max_features": "log2",
    "class_weight": None
}
```

The best search ROC-AUC was approximately 0.8796.

## 6.7 Validation caveat

The tuned model's reported cross-validation score comes from the same cross-validation process used to select hyperparameters. It is useful for model selection, but it should not be presented as an independent unbiased estimate of final generalization performance. A separate untouched test set with labels would be needed for that.
