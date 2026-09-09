import os
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "results/et_news_sentiment.csv"
OUTPUT_FILE = "results/daily_et_sentiment.csv"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\n" + "=" * 60)
    print("EXPERIMENT B - DAILY SENTIMENT AGGREGATION")
    print("=" * 60)

    print(f"\nLoading:")
    print(INPUT_FILE)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print(f"Rows loaded: {len(df):,}")

    required_columns = [
        "Date",
        "Trading_Date",
        "Headline",
        "Sentiment_Score",
        "Sentiment"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    return df


# ============================================================
# CLEAN DATA
# ============================================================

def clean_data(df):

    print("\n" + "-" * 60)
    print("CLEANING")
    print("-" * 60)

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df["Trading_Date"] = pd.to_datetime(
        df["Trading_Date"],
        errors="coerce"
    )

    df["Sentiment_Score"] = pd.to_numeric(
        df["Sentiment_Score"],
        errors="coerce"
    )

    before = len(df)

    df = df.dropna(
        subset=[
            "Trading_Date",
            "Sentiment_Score"
        ]
    ).copy()

    df = df.sort_values(
        ["Trading_Date", "Date"]
    ).reset_index(drop=True)

    print(
        f"Rows removed: {before - len(df):,}"
    )

    print(
        f"Rows remaining: {len(df):,}"
    )

    return df


# ============================================================
# AGGREGATE DAILY SENTIMENT
# ============================================================

def aggregate_daily(df):

    print("\n" + "-" * 60)
    print("AGGREGATING BY TRADING DATE")
    print("-" * 60)

    daily = (
        df.groupby("Trading_Date")
        .agg(
            Daily_Sentiment=(
                "Sentiment_Score",
                "mean"
            ),
            News_Count=(
                "Sentiment_Score",
                "count"
            ),
            Positive_Count=(
                "Sentiment",
                lambda x: (x == "positive").sum()
            ),
            Negative_Count=(
                "Sentiment",
                lambda x: (x == "negative").sum()
            ),
            Neutral_Count=(
                "Sentiment",
                lambda x: (x == "neutral").sum()
            )
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # Sentiment proportions
    # --------------------------------------------------------

    daily["Positive_Ratio"] = (
        daily["Positive_Count"]
        / daily["News_Count"]
    )

    daily["Negative_Ratio"] = (
        daily["Negative_Count"]
        / daily["News_Count"]
    )

    daily["Neutral_Ratio"] = (
        daily["Neutral_Count"]
        / daily["News_Count"]
    )

    daily = daily.sort_values(
        "Trading_Date"
    ).reset_index(drop=True)

    print(
        f"Trading dates: {len(daily):,}"
    )

    print(
        f"Average news/day: "
        f"{daily['News_Count'].mean():.2f}"
    )

    print(
        f"Minimum news/day: "
        f"{daily['News_Count'].min()}"
    )

    print(
        f"Maximum news/day: "
        f"{daily['News_Count'].max()}"
    )

    return daily


# ============================================================
# VALIDATE
# ============================================================

def validate(daily):

    print("\n" + "-" * 60)
    print("VALIDATION")
    print("-" * 60)

    print("\nMissing values:")

    print(
        daily.isna()
        .sum()
        .to_string()
    )

    print("\nDaily sentiment statistics:")

    print(
        daily["Daily_Sentiment"]
        .describe()
        .to_string()
    )

    print("\nDaily sentiment range:")

    print(
        f"Minimum: "
        f"{daily['Daily_Sentiment'].min():.6f}"
    )

    print(
        f"Maximum: "
        f"{daily['Daily_Sentiment'].max():.6f}"
    )

    # Check ratios
    ratio_sum = (
        daily["Positive_Ratio"]
        + daily["Negative_Ratio"]
        + daily["Neutral_Ratio"]
    )

    max_error = np.max(
        np.abs(ratio_sum - 1)
    )

    print(
        f"\nMaximum ratio-sum error: "
        f"{max_error:.10f}"
    )


# ============================================================
# SHOW SAMPLE
# ============================================================

def show_sample(daily):

    print("\n" + "-" * 60)
    print("SAMPLE DAILY RESULTS")
    print("-" * 60)

    print(
        daily.head(10)
        .to_string(index=False)
    )


# ============================================================
# SAVE
# ============================================================

def save_data(daily):

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True
    )

    daily.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "-" * 60)
    print("OUTPUT SAVED")
    print("-" * 60)

    print(f"\nFile:")
    print(OUTPUT_FILE)

    print(f"Rows: {len(daily):,}")


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_data()

    df = clean_data(df)

    daily = aggregate_daily(df)

    validate(daily)

    show_sample(daily)

    save_data(daily)

    print("\n" + "=" * 60)
    print("DAILY SENTIMENT AGGREGATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()