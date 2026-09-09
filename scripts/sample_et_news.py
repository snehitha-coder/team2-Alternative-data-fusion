"""
Experiment B - News Sampling

Input:
    results/et_news_prepared.csv

Output:
    results/et_news_sampled.csv

Purpose:
    Select a maximum of 50 headlines per trading day
    before running FinBERT.

A fixed random seed makes the experiment reproducible.
"""

import os
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "results/et_news_prepared.csv"
OUTPUT_FILE = "results/et_news_sampled20.csv"

MAX_HEADLINES_PER_DAY = 20

RANDOM_SEED = 42


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("EXPERIMENT B - NEWS SAMPLING")
    print("=" * 60)

    # --------------------------------------------------------
    # Load prepared news
    # --------------------------------------------------------

    if not os.path.exists(INPUT_FILE):

        print("\nERROR:")
        print(f"File not found: {INPUT_FILE}")

        print("\nRun first:")
        print("python scripts/prepare_et_news.py")

        return

    print("\nLoading:")
    print(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    print(f"Original headlines: {len(df):,}")

    # --------------------------------------------------------
    # Check columns
    # --------------------------------------------------------

    required_columns = [
        "Date",
        "Trading_Date",
        "Headline",
        "Headline link",
        "Archive"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:

        print("\nERROR - Missing columns:")
        print(missing)

        return

    # --------------------------------------------------------
    # Remove duplicate headlines
    # --------------------------------------------------------

    before = len(df)

    df = df.drop_duplicates(
        subset=["Trading_Date", "Headline"]
    ).copy()

    removed = before - len(df)

    print(
        f"Duplicate headlines removed: {removed:,}"
    )

    # --------------------------------------------------------
    # Make sure Trading_Date is a proper date
    # --------------------------------------------------------

    df["Trading_Date"] = pd.to_datetime(
        df["Trading_Date"],
        errors="coerce"
    )

    # Remove rows with invalid trading dates.
    invalid_dates = df["Trading_Date"].isna().sum()

    if invalid_dates > 0:

        print(
            f"Invalid Trading_Date rows removed: "
            f"{invalid_dates:,}"
        )

        df = df[
            df["Trading_Date"].notna()
        ].copy()

    # --------------------------------------------------------
    # Sort before sampling
    # --------------------------------------------------------

    df = df.sort_values(
        ["Trading_Date", "Headline"]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # SAMPLE MAXIMUM 50 HEADLINES PER TRADING DAY
    #
    # We sample INDICES instead of using groupby().apply().
    # This avoids the pandas grouping-column issue.
    # --------------------------------------------------------

    selected_indices = []

    grouped = df.groupby(
        "Trading_Date",
        sort=True
    )

    for trading_date, group in grouped:

        number_to_select = min(
            len(group),
            MAX_HEADLINES_PER_DAY
        )

        selected = group.sample(
            n=number_to_select,
            random_state=RANDOM_SEED
        )

        selected_indices.extend(
            selected.index.tolist()
        )

    # --------------------------------------------------------
    # Create sampled dataframe
    # --------------------------------------------------------

    sampled = df.loc[
        selected_indices
    ].copy()

    # Sort chronologically.
    sampled = sampled.sort_values(
        ["Trading_Date", "Headline"]
    ).reset_index(drop=True)

    # Convert Trading_Date back to YYYY-MM-DD.
    sampled["Trading_Date"] = (
        sampled["Trading_Date"]
        .dt.strftime("%Y-%m-%d")
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True
    )

    sampled.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    counts = (
        sampled
        .groupby("Trading_Date")
        .size()
    )

    print("\n" + "-" * 60)
    print("SAMPLING COMPLETE")
    print("-" * 60)

    print(
        f"\nOriginal headlines: "
        f"{len(df):,}"
    )

    print(
        f"Sampled headlines:  "
        f"{len(sampled):,}"
    )

    reduction = (
        1 - len(sampled) / len(df)
    ) * 100

    print(
        f"Reduction: "
        f"{reduction:.2f}%"
    )

    print(
        f"\nTrading days with news: "
        f"{len(counts):,}"
    )

    print(
        f"Average headlines/day: "
        f"{counts.mean():.2f}"
    )

    print(
        f"Median headlines/day: "
        f"{counts.median():.0f}"
    )

    print(
        f"Minimum headlines/day: "
        f"{counts.min()}"
    )

    print(
        f"Maximum headlines/day: "
        f"{counts.max()}"
    )

    # --------------------------------------------------------
    # VERIFY MAXIMUM
    # --------------------------------------------------------

    if counts.max() <= MAX_HEADLINES_PER_DAY:

        print(
            f"\n✓ Maximum {MAX_HEADLINES_PER_DAY} "
            f"headlines/day confirmed."
        )

    else:

        print(
            "\nERROR: More than the allowed "
            "number of headlines found."
        )

    # --------------------------------------------------------
    # SHOW SAMPLE
    # --------------------------------------------------------

    print("\n" + "-" * 60)
    print("SAMPLE")
    print("-" * 60)

    print(
        sampled[
            [
                "Date",
                "Trading_Date",
                "Headline"
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # DATE RANGE
    # --------------------------------------------------------

    print("\n" + "-" * 60)
    print("DATE RANGE")
    print("-" * 60)

    print(
        f"First trading date: "
        f"{sampled['Trading_Date'].min()}"
    )

    print(
        f"Last trading date:  "
        f"{sampled['Trading_Date'].max()}"
    )

    # --------------------------------------------------------
    # FINAL MESSAGE
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)

    print(
        f"\nSaved to:"
        f"\n{OUTPUT_FILE}"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()