# Titanic - Machine Learning from Disaster

A structured end-to-end machine learning project using the Kaggle Titanic competition. The objective is to predict whether a passenger survived the Titanic shipwreck using passenger and travel information.

> **Project status:** Model development and Kaggle submission file generation completed. Public leaderboard score can be added after submitting `submission.csv` on Kaggle.

## Project at a glance

| Item | Details |
|---|---|
| Problem type | Binary classification |
| Dataset | Kaggle Titanic: Machine Learning from Disaster |
| Training rows | 891 |
| Test rows | 418 |
| Target | `Survived` |
| Selected model | Tuned Random Forest Classifier |
| Validation strategy | Stratified 5-fold cross-validation |
| Primary selection metric | ROC-AUC |
| Submission format | `PassengerId`, `Survived` |

## Objective

Build a reproducible classification workflow that explores passenger data, creates useful features, compares baseline models, validates model performance, and generates predictions for the competition test set.

## Repository structure

```text
Day01-Titanic-Machine-Learning-from-Disaster/
│
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── titanic_complete_workflow.ipynb
├── docs/
│   ├── 01_project_overview.md
│   ├── 02_problem_statement.md
│   ├── 03_data_dictionary.md
│   ├── 04_exploratory_data_analysis.md
│   ├── 05_feature_engineering.md
│   ├── 06_modeling_and_validation.md
│   ├── 07_results_and_observations.md
│   └── 08_submission_guide.md
└── outputs/
    └── submission.csv
```

The notebook and submission file are generated artifacts. Add them to the matching folders after downloading them from your Kaggle notebook environment.

## Workflow

1. Understand the training and test datasets.
2. Inspect target distribution, missing values, duplicates, and feature types.
3. Perform exploratory data analysis (EDA).
4. Engineer features from passenger names, family information, tickets, and cabins.
5. Split the labeled data into a stratified training and validation set for the initial baseline.
6. Build a preprocessing and Logistic Regression pipeline.
7. Evaluate Logistic Regression variants using stratified cross-validation.
8. Train and tune a Random Forest model using `RandomizedSearchCV`.
9. Compare model performance and select a candidate based on cross-validation.
10. Fit the selected model on all labeled data and generate test predictions.
11. Export predictions in Kaggle submission format.

## Key findings from EDA

- Survival differed substantially by sex: female passengers had a higher observed survival rate than male passengers.
- Survival rates decreased across passenger classes from first class to third class.
- Family size and ticket group size showed non-linear associations with survival.
- Cabin information was missing for a large proportion of passengers.
- Passenger title, extracted from `Name`, provided a useful demographic signal.
- These are associations in the observed dataset, not causal conclusions.

## Model results

### Initial Logistic Regression holdout baseline

A stratified 80/20 train-validation split with `random_state=42` produced:

| Metric | Score |
|---|---:|
| Accuracy | 0.8380 |
| Precision | 0.8030 |
| Recall | 0.7681 |
| F1-score | 0.7852 |
| ROC-AUC | 0.8740 |

### Cross-validation comparison

The following are mean scores from 5-fold stratified cross-validation. The tuned Random Forest score was also the score used during hyperparameter selection, so it is not an independent final test estimate.

| Model / experiment | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression V1 | 0.8316 | 0.7929 | 0.7600 | 0.7754 | 0.8701 |
| Logistic Regression V2 | 0.8238 | 0.7811 | 0.7512 | 0.7651 | 0.8699 |
| Logistic Regression V3 | 0.8283 | 0.7873 | 0.7571 | 0.7711 | 0.8713 |
| Initial Random Forest | 0.8283 | 0.8024 | 0.7337 | 0.7657 | 0.8669 |
| Tuned Random Forest | 0.8384 | 0.8280 | 0.7309 | 0.7757 | 0.8796 |

The tuned Random Forest was selected as the final candidate because it achieved the highest mean ROC-AUC among the evaluated experiments. The difference is modest; cross-validation results should be interpreted with appropriate caution because hyperparameter selection used the same folds.

## Selected Random Forest configuration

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

Preprocessing was performed inside a scikit-learn pipeline:
- Numeric features: median imputation and standard scaling.
- Categorical features: most-frequent imputation and one-hot encoding.
- Unknown categories: ignored by the one-hot encoder.

## Running the project

1. Download `train.csv` and `test.csv` from the Kaggle Titanic competition.
2. Place them in a local `data/` directory, or update the notebook paths to match your environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Open and run `notebooks/titanic_complete_workflow.ipynb`.

The original Kaggle notebook used:

```text
/kaggle/input/titanic/train.csv
/kaggle/input/titanic/test.csv
```

Update these paths when running outside Kaggle.

## Kaggle submission

The final prediction file must contain exactly 418 rows and these two columns:

```text
PassengerId,Survived
```

The generated file is saved as `submission.csv` in the Kaggle working directory. See [Submission Guide](docs/08_submission_guide.md).

## Documentation

- [Project Overview](docs/01_project_overview.md)
- [Problem Statement](docs/02_problem_statement.md)
- [Data Dictionary](docs/03_data_dictionary.md)
- [Exploratory Data Analysis](docs/04_exploratory_data_analysis.md)
- [Feature Engineering](docs/05_feature_engineering.md)
- [Modeling and Validation](docs/06_modeling_and_validation.md)
- [Results and Observations](docs/07_results_and_observations.md)
- [Submission Guide](docs/08_submission_guide.md)

## Limitations

- The dataset is relatively small, so validation estimates can vary across splits.
- Some categorical levels are rare; their estimated effects can be unstable.
- Cabin data is heavily missing.
- Feature associations do not establish causation.
- The tuned model's cross-validation score is subject to model-selection optimism.
- No public leaderboard score is reported here until an actual Kaggle submission result is available.

## Acknowledgements

Dataset and competition: [Kaggle - Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic).

---

**Author:** Varad Parkhe  
**Project:** Machine Learning Practice - Day 01
