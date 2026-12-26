# 2. Problem Statement

## 2.1 Business / analytical context

The Titanic disaster is a historical event in which passenger survival was not evenly distributed. Passenger attributes and travel-related information may contain patterns associated with survival outcomes.

The machine learning task is to learn these patterns from passengers whose outcomes are known and use the trained model to predict outcomes for passengers in an unlabeled test dataset.

## 2.2 Problem definition

Given passenger-level information, predict the binary target:

- `0` — Did not survive
- `1` — Survived

This is a **supervised binary classification** task.

## 2.3 Input features

The supplied data includes information such as:

- Passenger class
- Name and title
- Sex
- Age
- Number of siblings/spouses aboard
- Number of parents/children aboard
- Ticket identifier
- Fare
- Cabin
- Port of embarkation

## 2.4 Target variable

`Survived` is available only in the training dataset. It is the variable the model learns to predict.

Training target distribution:

| Outcome | Passengers | Percentage |
|---|---:|---:|
| Did not survive (`0`) | 549 | 61.62% |
| Survived (`1`) | 342 | 38.38% |
| **Total** | **891** | **100%** |

## 2.5 Evaluation approach

The project used:
- A stratified 80/20 holdout split for the initial Logistic Regression baseline.
- Stratified 5-fold cross-validation for model comparison.
- ROC-AUC as the primary metric during Random Forest hyperparameter search.

Accuracy, precision, recall, F1-score, and ROC-AUC were also reported to provide a broader view of classification performance.

## 2.6 Scope

Included:
- Data inspection and EDA
- Feature engineering
- Pipeline-based preprocessing
- Logistic Regression baseline and feature-set experiments
- Random Forest model and hyperparameter tuning
- Test prediction and submission file creation

Not included:
- Claims of causal relationships
- Deployment as a production service
- A verified Kaggle public leaderboard score (to be added after submission)
