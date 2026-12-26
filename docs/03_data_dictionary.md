# 3. Data Dictionary

The competition provides a labeled training dataset and an unlabeled test dataset.

| Column | Description | Type | Notes |
|---|---|---|---|
| `PassengerId` | Unique passenger identifier | Integer | Used to align predictions with passengers; excluded from model features. |
| `Survived` | Survival outcome | Binary | Target available only in training data. |
| `Pclass` | Ticket class (1, 2, or 3) | Categorical | Treated as categorical in modeling. |
| `Name` | Passenger name | Text | Used to extract passenger title; raw text excluded from the model. |
| `Sex` | Passenger sex | Categorical | Used as a model feature. |
| `Age` | Passenger age in years | Numeric | Contains missing values. |
| `SibSp` | Number of siblings/spouses aboard | Numeric | Used in family-related feature engineering. |
| `Parch` | Number of parents/children aboard | Numeric | Used in family-related feature engineering. |
| `Ticket` | Ticket identifier | Text | Used to calculate ticket group size; raw value excluded from the model. |
| `Fare` | Passenger fare | Numeric | Used as a model feature. |
| `Cabin` | Cabin identifier | Text | Heavily missing; used to derive deck and cabin-availability features. |
| `Embarked` | Port of embarkation | Categorical | Contains a small number of missing values. |

## Initial data quality observations

Training data:
- 891 rows and 12 columns.
- `Cabin`: 687 missing values (approximately 77.1%).
- `Age`: 177 missing values (approximately 19.9%).
- `Embarked`: 2 missing values (approximately 0.2%).
- No duplicate rows or duplicate `PassengerId` values were found during the initial checks.

Test data:
- 418 rows and 11 columns.
- `Cabin` and `Age` also contain missing values.
- The target column `Survived` is not present.

## Important handling note

Missing-value imputation was fitted inside the model pipeline using only the training portion of each fit/fold. This keeps preprocessing aligned with the validation procedure.
