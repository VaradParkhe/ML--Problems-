# 5. Feature Engineering

Feature engineering was applied consistently to training and test data. Derived features were created without using the target variable.

## 5.1 Title extraction

Passenger title was extracted from `Name` using the text between the comma and period.

```python
df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.")
```

The common titles `Mr`, `Miss`, `Mrs`, and `Master` were retained. Other titles were grouped into `Rare`:

```python
df["Title_Grouped"] = df["Title"].where(
    df["Title"].isin(["Mr", "Miss", "Mrs", "Master"]),
    "Rare"
)
```

## 5.2 Family size

```python
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
```

This combines the two family-count variables and includes the passenger.

## 5.3 Is alone

```python
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
```

This binary feature indicates whether the passenger was traveling without listed family members.

## 5.4 Ticket group size

Ticket counts were calculated using the combined train and test feature data. This uses ticket identifiers only and does not use survival labels.

```python
combined = pd.concat([train_engineered, test_engineered], axis=0)
ticket_counts = combined["Ticket"].value_counts()

for df in [train_engineered, test_engineered]:
    df["TicketGroupSize"] = df["Ticket"].map(ticket_counts)
```

## 5.5 Ticket group category

Ticket group size was categorized as:
- `Alone`: ticket group size 1
- `Small Group`: ticket group size 2–4
- `Large Group`: ticket group size 5 or more

```python
df["TicketGroup"] = pd.cut(
    df["TicketGroupSize"],
    bins=[0, 1, 4, float("inf")],
    labels=["Alone", "Small Group", "Large Group"]
)
```

## 5.6 Cabin-derived features

```python
df["Deck"] = df["Cabin"].str[0]
df["CabinAvailable"] = df["Cabin"].notna().astype(int)
```

`Deck` retains the first letter of the cabin identifier. `CabinAvailable` records whether a cabin value was supplied.

## 5.7 Fare per person

```python
df["FarePerPerson"] = df["Fare"] / df["TicketGroupSize"]
```

This feature was explored but was not retained in the final V3 feature set used by the selected Random Forest.

## 5.8 Feature-set decisions

Several feature combinations were compared. The final selected model used the cleaner V3 feature set.

Final V3 numeric features:
- `Age`
- `SibSp`
- `Parch`
- `Fare`
- `FamilySize`
- `IsAlone`
- `CabinAvailable`

Final V3 categorical features:
- `Pclass`
- `Sex`
- `Embarked`
- `Deck`
- `Title_Grouped`

The raw identifier/text columns `PassengerId`, `Name`, `Ticket`, and `Cabin` were not passed directly to the model. `Title`, `TicketGroupSize`, `TicketGroup`, and `FarePerPerson` were excluded from the final V3 model.

## 5.9 Preprocessing

Numeric pipeline:
1. Median imputation
2. Standard scaling

Categorical pipeline:
1. Most-frequent imputation
2. One-hot encoding with `handle_unknown="ignore"` and `drop="first"`

All preprocessing steps were fitted within scikit-learn pipelines to reduce validation leakage.
