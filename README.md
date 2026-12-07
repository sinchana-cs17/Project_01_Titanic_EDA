# Project 01 — Exploratory Data Analysis (EDA) on Titanic

A complete beginner-friendly Python project based on the uploaded InternCircle Project 01 learner guide.

## Questions answered
1. Did women survive more often than men?
2. Did passenger ticket class matter?
3. Was age related to survival?

## Project requirements covered
- DataFrame inspection: `shape`, `head()`, `info()` and `describe()`.
- Missing-value inspection with `isna().sum()`.
- Age imputation using the median for the same passenger class and sex.
- Removal of the mostly empty `deck` column.
- Filling `embarked` with its most common value.
- Duplicate-row counting and data-type checks.
- Survival rate comparisons by sex, passenger class and age band.
- Charts, numerical findings and a written EDA summary.

## Requirements
- Python 3.10 or newer
- Internet connection for the first dataset download

## Run in VS Code (Windows)
1. Extract the ZIP file.
2. Open the extracted `Project_01_Titanic_EDA` folder in VS Code.
3. Open **Terminal** and run:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

If PowerShell blocks environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

The first run loads the dataset using `seaborn.load_dataset("titanic")` and caches it as `data/titanic.csv`. Later runs use the local copy.

## Run with Jupyter Notebook

```bash
jupyter notebook
```

Open `Titanic_EDA.ipynb` and select **Run All**. The first run also needs internet access to download the dataset.

## Internet / dataset note
The learner guide specifies Seaborn's Titanic dataset. The dataset is not copied into this ZIP; it is downloaded by Seaborn on the first run. If the download fails, connect to the internet and retry. You can also put a compatible Titanic CSV at `data/titanic.csv`, or specify another CSV:

```bash
python main.py --input path/to/titanic.csv
```

The CSV must include at least these columns: `survived`, `pclass`, `sex`, `age`, `fare`, and `embarked`. If it contains a `deck` column, the program drops it as described in the guide.

## Generated outputs
The program creates:
- `data/titanic.csv` — cached source dataset
- `data/titanic_cleaned.csv` — cleaned dataset with `age_band`
- `outputs/initial_data_inspection.txt` — shape, head, info, describe, missing values and duplicate count
- `outputs/missing_values_comparison.csv` — missing counts before and after cleaning
- `outputs/survival_by_sex.csv`
- `outputs/survival_by_class.csv`
- `outputs/survival_by_age_band.csv`
- `outputs/01_survival_by_sex.png`
- `outputs/02_survival_by_class.png`
- `outputs/03_survival_by_age_band.png`
- `outputs/04_age_distribution_by_survival.png`
- `outputs/05_missing_values_before_after.png` (when there were missing values)
- `outputs/titanic_eda_dashboard.png`
- `outputs/eda_summary.md` — three numerical findings and limitations
- `outputs/cleaning_notes.txt`

## Cleaning choices
- **Age:** fill missing values with the median age for the same `pclass` and `sex`, then use the overall median as a fallback.
- **Deck:** drop because it is mostly empty in the Seaborn Titanic dataset.
- **Embarked:** fill with the mode (most frequent value).
- **Duplicates:** count and report them. Do not delete automatically without examining the records.
- **Data types:** keep `survived` and `pclass` numeric; convert `sex` and `embarked` to categorical types.

## Interpretation note
The results describe the historical Titanic dataset only. Survival rates are associations, not proof that one variable caused an outcome.
