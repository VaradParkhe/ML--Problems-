# 1. Project Overview

## 1.1 Introduction

The Titanic - Machine Learning from Disaster project is a binary classification problem based on passenger information from the Titanic disaster. The goal is to predict whether a passenger survived (`1`) or did not survive (`0`).

This project follows a structured machine learning workflow, from initial data understanding and exploratory analysis through feature engineering, model validation, model selection, and submission file generation.

## 1.2 Project objectives

- Understand the structure and quality of the supplied datasets.
- Identify patterns associated with passenger survival.
- Handle missing values and categorical variables through reproducible preprocessing pipelines.
- Create meaningful features from existing passenger information.
- Establish a baseline model.
- Compare Logistic Regression and Random Forest models.
- Tune the selected model using cross-validation.
- Generate predictions in the required Kaggle submission format.

## 1.3 Dataset summary

| Dataset | Rows | Columns |
|---|---:|---:|
| Training | 891 | 12 |
| Test | 418 | 11 |

The training dataset contains the target variable `Survived`; the test dataset does not.

## 1.4 Project workflow

1. Data loading and inspection
2. Data quality checks
3. Target analysis
4. Exploratory data analysis
5. Feature engineering
6. Preprocessing pipeline construction
7. Baseline Logistic Regression
8. Cross-validation experiments
9. Random Forest training and tuning
10. Final model fitting and prediction export

## 1.5 Tools and technologies

- Python
- pandas and NumPy
- Matplotlib and Seaborn
- scikit-learn
- Jupyter Notebook / Kaggle Notebooks
- Git and GitHub

## 1.6 Expected deliverables

- A reproducible notebook containing the analysis and modeling workflow.
- Project documentation explaining decisions and findings.
- A Kaggle-compatible `submission.csv` file.
