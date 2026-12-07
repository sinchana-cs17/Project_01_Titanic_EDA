# Project Report — Exploratory Data Analysis (EDA) on Titanic

## 1. Introduction
Exploratory Data Analysis (EDA) is used to inspect, clean and summarize data before drawing conclusions. This project uses the Titanic passenger dataset and Pandas to compare survival patterns.

## 2. Objectives
- Load and inspect a DataFrame using `shape`, `head`, `info` and `describe`.
- Identify missing values and exact duplicate rows.
- Apply and explain missing-value treatments.
- Compare survival rates by sex, passenger class and age band.
- Write three findings supported by percentages.

## 3. Dataset
The project uses the Seaborn Titanic dataset. It is downloaded on first run and cached locally. Important columns include `survived`, `pclass`, `sex`, `age`, `fare`, `embarked` and `deck`.

## 4. Tools
Python, Pandas, Seaborn and Matplotlib. Jupyter Notebook is included for interactive execution.

## 5. Methodology
1. Load the Titanic dataset and inspect its shape, first rows, data types and descriptive statistics.
2. Count missing values and exact duplicate rows.
3. Fill missing ages using the median for the passenger's class and sex group, with the overall median as fallback.
4. Drop `deck` because it is mostly empty and fill missing `embarked` values using the mode.
5. Convert relevant categorical columns and create age bands with `pd.cut`.
6. Calculate survival rates by sex, class and age band.
7. Visualize the results and create a numerical summary.

## 6. Results
After running `python main.py`, see `outputs/eda_summary.md` for the actual numerical findings produced from the downloaded Titanic dataset. The output includes one-sentence answers to all three questions.

## 7. Conclusion
The grouped analysis demonstrates how Pandas can be used to clean passenger data, calculate survival rates and communicate findings with clear charts and numerical summaries.

## 8. Limitations
The dataset is historical and limited in size. Imputation choices can affect results. The analysis is descriptive and does not establish causation.
