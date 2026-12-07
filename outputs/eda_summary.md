# Project 01 — Exploratory Data Analysis (EDA) on Titanic

## Three questions
1. Did women survive more often than men?
2. Did passenger ticket class matter?
3. Was age related to survival?

## Dataset overview
- Raw dataset rows: 891
- Cleaned dataset rows: 891
- Number of columns after cleaning and feature creation: 15
- Overall survival rate: 38.4%
- Exact duplicate rows detected: 107 (counted, not automatically deleted)

## Data cleaning decisions
- **Age:** missing ages were filled with the median age for passengers in the same passenger class and sex group. Any remaining missing ages were filled using the overall median age.
- **Deck:** removed because the column contains a large amount of missing information, as specified by the learner guide.
- **Embarked:** missing values were filled with the most common embarkation port.
- **Duplicates:** counted and reported. They were not automatically removed, to avoid deleting records without checking them.
- **Age bands:** created using the ranges 0–12, 12–18, 18–40, 40–60 and 60–100 years.

## Findings
- **Sex:** female survival rate was 74.2% and male survival rate was 18.9%.
- **Passenger class:** class 1 had the highest survival rate (63.0%); class 3 had the lowest (24.2%).
- **Age:** the age band with the highest observed survival rate was Child (58.0%).

## Conclusion
The grouped comparisons show how survival rates differed across sex, passenger class and age bands in this historical dataset. These are descriptive associations; they do not prove that any one factor caused survival.

## Limitations
The dataset is historical and relatively small. Some values are missing and were imputed using group medians or the most common category. The analysis describes this dataset only and should not be treated as a general rule for other situations.

## Files generated
See the `outputs/` folder for the inspection log, missing-value comparison, grouped result tables, charts and dashboard.
