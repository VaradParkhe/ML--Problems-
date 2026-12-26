# 4. Exploratory Data Analysis

## 4.1 Target distribution

The training target contains 549 non-survivors (61.62%) and 342 survivors (38.38%). The classes are not evenly distributed, so stratified splitting and multiple evaluation metrics were used.

## 4.2 Survival by sex

Observed survival rates:
- Female: 74.20%
- Male: 18.89%

Sex showed a strong association with survival in this dataset.

## 4.3 Survival by passenger class

| Passenger class | Observed survival rate |
|---|---:|
| 1st | 62.96% |
| 2nd | 47.28% |
| 3rd | 24.24% |

Survival rates were lower in the lower passenger classes in the observed training data.

## 4.4 Sex and passenger class together

| Class | Female survival | Male survival |
|---|---:|---:|
| 1st | 96.81% | 36.89% |
| 2nd | 92.11% | 15.74% |
| 3rd | 50.00% | 13.54% |

This comparison shows why examining features jointly can reveal patterns hidden by one-variable summaries.

## 4.5 Age

Age was missing for 177 training passengers. The observed age-group analysis suggested differences between age bands, but the original bin boundaries are not included in this report. Age was retained as a numeric feature and imputed within the pipeline.

## 4.6 Family size

`FamilySize` was defined as:

```python
FamilySize = SibSp + Parch + 1
```

Observed survival was higher for some small family sizes, while larger groups showed less consistent rates. Some family-size categories had few observations, so their rates should not be interpreted as stable estimates.

## 4.7 Fare and passenger class

Median fare by class:
- 1st class: 60.2875
- 2nd class: 14.25
- 3rd class: 8.05

The median fare was 26 for survivors and 10.5 for non-survivors. Fare is related to passenger class, so these variables may contain overlapping information.

## 4.8 Missing cabin information

Cabin was missing for 687 of 891 training passengers. Passengers with a recorded cabin had a higher observed survival rate than passengers without a recorded cabin. This association may also reflect passenger class and other differences; it should not be interpreted as a causal cabin effect.

## 4.9 Ticket patterns

There were 681 unique ticket values in the training data, and 134 ticket values appeared more than once. Ticket group size was explored as a possible feature.

## 4.10 EDA conclusion

The strongest observed patterns involved sex and passenger class. Family and ticket group information, age, fare, title, and cabin availability were also investigated as candidate signals. EDA findings informed feature engineering but were not treated as proof of causation.
