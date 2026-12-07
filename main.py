from pathlib import Path
import argparse
import io
import contextlib
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
RAW_DATA_PATH = DATA_DIR / "titanic.csv"
CLEAN_DATA_PATH = DATA_DIR / "titanic_cleaned.csv"

REQUIRED_COLUMNS = {"survived", "pclass", "sex", "age", "fare", "embarked"}


def load_data(input_path=None):
    """Load Titanic data from a supplied CSV, local cache, or Seaborn's dataset source."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if input_path:
        csv_path = Path(input_path).expanduser()
        if not csv_path.is_file():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        df = pd.read_csv(csv_path)
        print(f"Loaded custom dataset: {csv_path}")
    elif RAW_DATA_PATH.is_file():
        df = pd.read_csv(RAW_DATA_PATH)
        print(f"Loaded local dataset: {RAW_DATA_PATH}")
    else:
        try:
            df = sns.load_dataset("titanic")
        except Exception as exc:
            raise RuntimeError(
                "Could not download the Titanic dataset. Connect to the internet and run again. "
                "The first run uses seaborn.load_dataset('titanic') and saves data/titanic.csv. "
                "Alternatively, place a Titanic CSV at data/titanic.csv or run with --input path/to/file.csv."
            ) from exc
        df.to_csv(RAW_DATA_PATH, index=False)
        print(f"Downloaded and cached Titanic dataset: {RAW_DATA_PATH}")

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")
    return df


def inspect_data(df):
    """Save the initial DataFrame inspection requested in the learner guide."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        print("DATASET SHAPE")
        print(df.shape)
        print("\nFIRST FIVE ROWS")
        print(df.head().to_string())
        print("\nDATAFRAME INFO")
        df.info()
        print("\nDESCRIPTIVE STATISTICS")
        print(df.describe(include="all").to_string())
        print("\nMISSING VALUES")
        print(df.isna().sum().to_string())
        print("\nEXACT DUPLICATE ROW COUNT")
        print(int(df.duplicated().sum()))
    inspection = buffer.getvalue()
    (OUTPUT_DIR / "initial_data_inspection.txt").write_text(inspection, encoding="utf-8")
    return inspection


def clean_data(raw_df):
    """Apply the cleaning choices specified by the Project 01 guide."""
    df = raw_df.copy()
    missing_before = df.isna().sum().rename("missing_before")
    duplicate_count = int(df.duplicated().sum())

    # Fill age using the median for the same passenger class and sex.
    class_sex_medians = df.groupby(["pclass", "sex"], observed=True)["age"].transform("median")
    overall_age_median = df["age"].median()
    df["age"] = df["age"].fillna(class_sex_medians).fillna(overall_age_median)

    # Fill embarkation port with the most frequent value.
    embarked_mode = df["embarked"].mode(dropna=True)
    if not embarked_mode.empty:
        df["embarked"] = df["embarked"].fillna(embarked_mode.iloc[0])

    # The deck column is mostly empty in the Seaborn Titanic dataset, so remove it.
    if "deck" in df.columns:
        df = df.drop(columns=["deck"])

    # Set useful data types. pclass and survived stay numeric for calculations.
    df["sex"] = df["sex"].astype("category")
    df["embarked"] = df["embarked"].astype("category")
    if "class" in df.columns:
        df["class"] = df["class"].astype("category")

    # Age bands are used to compare survival among age groups.
    age_labels = ["Child", "Teen", "Adult", "Middle-aged", "Senior"]
    df["age_band"] = pd.cut(
        df["age"],
        bins=[0, 12, 18, 40, 60, 100],
        labels=age_labels,
        include_lowest=True,
    )

    missing_after = df.isna().sum().rename("missing_after")
    missing_table = pd.concat([missing_before, missing_after], axis=1).fillna(0).astype(int)
    # We count exact duplicates but do not automatically delete them: the guide asks to
    # inspect duplicates, and repeated-looking passenger records should not be removed blindly.
    return df, missing_table, duplicate_count


def calculate_survival_tables(df):
    """Calculate survival rates by sex, passenger class and age band."""
    by_sex = (
        df.groupby("sex", observed=True)["survived"]
        .agg(survival_rate="mean", passenger_count="count")
        .sort_values("survival_rate", ascending=False)
    )
    by_class = (
        df.groupby("pclass", observed=True)["survived"]
        .agg(survival_rate="mean", passenger_count="count")
        .sort_values("survival_rate", ascending=False)
    )
    by_age = (
        df.dropna(subset=["age_band"])
        .groupby("age_band", observed=True)["survived"]
        .agg(survival_rate="mean", passenger_count="count")
        .sort_values("survival_rate", ascending=False)
    )
    return by_sex, by_class, by_age


def create_charts(df, by_sex, by_class, by_age, missing_table):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="colorblind")

    # 1. Survival rate by sex.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    values = by_sex["survival_rate"].sort_values(ascending=False) * 100
    values.plot(kind="bar", ax=ax)
    ax.set(title="Survival rates differed between female and male passengers",
           xlabel="Sex", ylabel="Passengers who survived (%)", ylim=(0, 100))
    ax.tick_params(axis="x", rotation=0)
    for i, v in enumerate(values):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_survival_by_sex.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Survival rate by passenger class.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    class_values = by_class.sort_index()["survival_rate"] * 100
    class_values.plot(kind="bar", ax=ax)
    ax.set(title="Survival rates differed across passenger classes",
           xlabel="Passenger class (1 = first, 3 = third)",
           ylabel="Passengers who survived (%)", ylim=(0, 100))
    ax.tick_params(axis="x", rotation=0)
    for i, v in enumerate(class_values):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_survival_by_class.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Survival rate by age band.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    age_values = by_age["survival_rate"] * 100
    age_values.plot(kind="bar", ax=ax)
    ax.set(title="Survival rate changed across passenger age groups",
           xlabel="Age band", ylabel="Passengers who survived (%)", ylim=(0, 100))
    ax.tick_params(axis="x", rotation=20)
    for i, v in enumerate(age_values):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_survival_by_age_band.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Age distribution for survived and not-survived passengers.
    plot_df = df.copy()
    plot_df["survival_outcome"] = plot_df["survived"].map({0: "Did not survive", 1: "Survived"})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(data=plot_df, x="age", hue="survival_outcome",
                 hue_order=["Did not survive", "Survived"], bins=25, kde=True,
                 stat="count", common_norm=False, palette="colorblind", ax=ax)
    ax.set(title="Passenger ages show overlapping distributions by survival outcome",
           xlabel="Age (years)", ylabel="Number of passengers")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_age_distribution_by_survival.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Missingness before and after cleaning for columns that had gaps.
    missing_plot = missing_table[missing_table["missing_before"] > 0]
    if not missing_plot.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        missing_plot.plot(kind="bar", ax=ax)
        ax.set(title="Missing-value counts before and after cleaning",
               xlabel="Column", ylabel="Missing values")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "05_missing_values_before_after.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Combined 2x2 dashboard.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    values = by_sex["survival_rate"].sort_values(ascending=False) * 100
    values.plot(kind="bar", ax=axes[0, 0])
    axes[0, 0].set(title="Survival by sex", xlabel="Sex", ylabel="Survival rate (%)", ylim=(0, 100))
    axes[0, 0].tick_params(axis="x", rotation=0)

    class_values = by_class.sort_index()["survival_rate"] * 100
    class_values.plot(kind="bar", ax=axes[0, 1])
    axes[0, 1].set(title="Survival by passenger class", xlabel="Class", ylabel="Survival rate (%)", ylim=(0, 100))
    axes[0, 1].tick_params(axis="x", rotation=0)

    age_values = by_age["survival_rate"] * 100
    age_values.plot(kind="bar", ax=axes[1, 0])
    axes[1, 0].set(title="Survival by age band", xlabel="Age band", ylabel="Survival rate (%)", ylim=(0, 100))
    axes[1, 0].tick_params(axis="x", rotation=20)

    sns.histplot(data=plot_df, x="age", hue="survival_outcome",
                 hue_order=["Did not survive", "Survived"], bins=25, kde=True,
                 stat="count", common_norm=False, palette="colorblind", ax=axes[1, 1])
    axes[1, 1].set(title="Age distribution", xlabel="Age (years)", ylabel="Passengers")

    fig.suptitle("Titanic Exploratory Data Analysis Dashboard", fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "titanic_eda_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_results(raw_df, clean_df, missing_table, duplicate_count, by_sex, by_class, by_age):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN_DATA_PATH, index=False)
    missing_table.to_csv(OUTPUT_DIR / "missing_values_comparison.csv")
    by_sex.to_csv(OUTPUT_DIR / "survival_by_sex.csv")
    by_class.to_csv(OUTPUT_DIR / "survival_by_class.csv")
    by_age.to_csv(OUTPUT_DIR / "survival_by_age_band.csv")

    def pct(value):
        return f"{value * 100:.1f}%"

    female_rate = by_sex.loc["female", "survival_rate"] if "female" in by_sex.index else float("nan")
    male_rate = by_sex.loc["male", "survival_rate"] if "male" in by_sex.index else float("nan")
    best_class = by_class["survival_rate"].idxmax()
    worst_class = by_class["survival_rate"].idxmin()
    best_age = by_age["survival_rate"].idxmax() if not by_age.empty else "Not available"
    overall_rate = clean_df["survived"].mean()

    summary = f"""# Project 01 — Exploratory Data Analysis (EDA) on Titanic

## Three questions
1. Did women survive more often than men?
2. Did passenger ticket class matter?
3. Was age related to survival?

## Dataset overview
- Raw dataset rows: {len(raw_df):,}
- Cleaned dataset rows: {len(clean_df):,}
- Number of columns after cleaning and feature creation: {clean_df.shape[1]}
- Overall survival rate: {pct(overall_rate)}
- Exact duplicate rows detected: {duplicate_count:,} (counted, not automatically deleted)

## Data cleaning decisions
- **Age:** missing ages were filled with the median age for passengers in the same passenger class and sex group. Any remaining missing ages were filled using the overall median age.
- **Deck:** removed because the column contains a large amount of missing information, as specified by the learner guide.
- **Embarked:** missing values were filled with the most common embarkation port.
- **Duplicates:** counted and reported. They were not automatically removed, to avoid deleting records without checking them.
- **Age bands:** created using the ranges 0–12, 12–18, 18–40, 40–60 and 60–100 years.

## Findings
- **Sex:** female survival rate was {pct(female_rate)} and male survival rate was {pct(male_rate)}.
- **Passenger class:** class {best_class} had the highest survival rate ({pct(by_class.loc[best_class, 'survival_rate'])}); class {worst_class} had the lowest ({pct(by_class.loc[worst_class, 'survival_rate'])}).
- **Age:** the age band with the highest observed survival rate was {best_age} ({pct(by_age.loc[best_age, 'survival_rate']) if best_age in by_age.index else 'not available'}).

## Conclusion
The grouped comparisons show how survival rates differed across sex, passenger class and age bands in this historical dataset. These are descriptive associations; they do not prove that any one factor caused survival.

## Limitations
The dataset is historical and relatively small. Some values are missing and were imputed using group medians or the most common category. The analysis describes this dataset only and should not be treated as a general rule for other situations.

## Files generated
See the `outputs/` folder for the inspection log, missing-value comparison, grouped result tables, charts and dashboard.
"""
    (OUTPUT_DIR / "eda_summary.md").write_text(summary, encoding="utf-8")

    (OUTPUT_DIR / "cleaning_notes.txt").write_text(
        "PROJECT 01 - DATA CLEANING NOTES\n"
        f"Original shape: {raw_df.shape}\n"
        f"Cleaned shape: {clean_df.shape}\n"
        f"Exact duplicate rows found: {duplicate_count}\n\n"
        "Age: filled with median age for the same pclass and sex, then overall median as fallback.\n"
        "Deck: removed because it is mostly empty in the Titanic dataset.\n"
        "Embarked: filled with the mode (most common value).\n"
        "Duplicates: counted, not automatically dropped.\n"
        "Types: sex and embarked are categorical; survived and pclass remain numeric.\n",
        encoding="utf-8",
    )


def run_analysis(input_path=None):
    raw_df = load_data(input_path)
    inspection = inspect_data(raw_df)
    clean_df, missing_table, duplicate_count = clean_data(raw_df)
    by_sex, by_class, by_age = calculate_survival_tables(clean_df)
    create_charts(clean_df, by_sex, by_class, by_age, missing_table)
    write_results(raw_df, clean_df, missing_table, duplicate_count, by_sex, by_class, by_age)

    print("\nDATASET INSPECTION")
    print(inspection[:1800])
    print("\nSURVIVAL BY SEX")
    print((by_sex * 100).round(1).to_string())
    print("\nSURVIVAL BY PASSENGER CLASS")
    print((by_class.assign(survival_rate=by_class["survival_rate"] * 100)).round(1).to_string())
    print("\nSURVIVAL BY AGE BAND")
    print((by_age.assign(survival_rate=by_age["survival_rate"] * 100)).round(1).to_string())
    print(f"\nCompleted. Cleaned data: {CLEAN_DATA_PATH}")
    print(f"Results and charts: {OUTPUT_DIR}")
    return clean_df, by_sex, by_class, by_age


def main():
    parser = argparse.ArgumentParser(description="Exploratory Data Analysis of the Titanic dataset.")
    parser.add_argument("--input", help="Optional path to a Titanic CSV file.")
    args = parser.parse_args()
    run_analysis(args.input)


if __name__ == "__main__":
    main()
