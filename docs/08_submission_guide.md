# 8. Kaggle Submission Guide

## 8.1 Generate predictions

After selecting the tuned Random Forest configuration, fit the complete pipeline on all labeled training rows and predict the competition test data.

The final test feature columns must match the V3 training feature columns and remain in the same order.

## 8.2 Required submission format

The CSV must contain exactly two columns:

| Column | Meaning |
|---|---|
| `PassengerId` | Passenger identifier from the competition test dataset |
| `Survived` | Predicted class: 0 or 1 |

Expected shape: **418 rows × 2 columns** (not counting the CSV header).

Example:

```csv
PassengerId,Survived
892,0
893,0
894,0
895,0
896,0
```

The values above are an example of the file preview, not a statement about the complete prediction vector.

## 8.3 Save the file

In the Kaggle notebook environment:

```python
submission.to_csv(
    "/kaggle/working/submission.csv",
    index=False
)
```

## 8.4 Validate the file

```python
assert submission.shape == (418, 2)
assert submission.columns.tolist() == ["PassengerId", "Survived"]
assert submission["Survived"].isin([0, 1]).all()
assert submission["PassengerId"].is_unique
```

## 8.5 Submit on Kaggle

1. Save the Kaggle notebook version and run all cells.
2. Wait for the notebook execution to complete successfully.
3. Open the Titanic competition page.
4. Navigate to the **Submit Predictions** section.
5. Select the generated `submission.csv` file from the notebook output.
6. Submit the file.
7. Record the public leaderboard score and submission date in this document and the root README.

Competition page: https://www.kaggle.com/competitions/titanic

## 8.6 Add the artifact to GitHub

Download `submission.csv` from the Kaggle notebook output and place it in the repository's `outputs/` directory if you want to publish the generated artifact. Do not include private credentials, API tokens, or other secrets in the repository.
