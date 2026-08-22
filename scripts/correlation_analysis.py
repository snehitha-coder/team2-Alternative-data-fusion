import os
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Phase 2 — Engineered Feature Correlation & Redundancy Analysis
# ============================================================

INPUT_PATH = "results/microstructure_features.csv"

# Raw market variables
OHLCV_COLS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]

# Engineered market / microstructure features
FEATURE_COLS = [
    "intraday_range_pct",
    "overnight_gap_pct",
    "daily_return",
    "volume_shock",
    "parkinson_vol",
    "range_expansion",
]

# Correlation threshold used to flag potentially redundant features
MULTICOLLINEARITY_THRESHOLD = 0.70

# Output paths
FEATURE_CORR_OUTPUT = (
    "results/feature_correlation_matrix.csv"
)

FEATURE_OHLCV_CORR_OUTPUT = (
    "results/feature_vs_ohlcv_correlation.csv"
)

HEATMAP_OUTPUT = (
    "results/feature_correlation_heatmap.png"
)


# ============================================================
# 1. Load Data
# ============================================================

def load_data() -> pd.DataFrame:
    """Load the engineered feature dataset."""

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(
        INPUT_PATH,
        parse_dates=["Date"]
    )

    print("\n=== Dataset Loaded ===")
    print(f"Rows    : {len(df)}")
    print(f"Columns : {len(df.columns)}")
    print(f"Date range: {df['Date'].min().date()} "
          f"to {df['Date'].max().date()}")

    return df


# ============================================================
# 2. Validate Required Columns
# ============================================================

def validate_columns(df: pd.DataFrame) -> None:
    """Ensure all required columns are present."""

    required_columns = (
        ["Date"]
        + OHLCV_COLS
        + FEATURE_COLS
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(
                f"  - {column}"
                for column in missing_columns
            )
        )

    print("\n=== Column Validation ===")
    print("All required columns are present.")


# ============================================================
# 3. Check Feature Missing Values
# ============================================================

def check_feature_missing_values(
    df: pd.DataFrame
) -> None:
    """
    Report missing values in engineered features.

    Missing values at the beginning of the dataset can occur
    naturally for features requiring previous-day information.
    """

    missing = df[FEATURE_COLS].isna().sum()

    print("\n=== Missing Values in Engineered Features ===")

    for feature, count in missing.items():
        if count > 0:
            print(f"  {feature}: {count}")

    if missing.sum() == 0:
        print("  No missing values found.")
    else:
        print(
            "\nMissing values are retained as NaN. "
            "Pandas correlation automatically excludes "
            "missing observations pairwise."
        )


# ============================================================
# 4. Feature-to-Feature Correlation
# ============================================================

def compute_feature_correlation(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate correlations among engineered features.

    Used to identify potential feature redundancy
    and multicollinearity.
    """

    correlation_matrix = (
        df[FEATURE_COLS]
        .corr(method="pearson")
    )

    correlation_matrix.to_csv(
        FEATURE_CORR_OUTPUT
    )

    print(
        "\n=== Engineered Feature-to-Feature "
        "Correlation Matrix ==="
    )

    print(
        correlation_matrix.round(3)
    )

    print(
        f"\n=== Potential Redundancy "
        f"(|correlation| > "
        f"{MULTICOLLINEARITY_THRESHOLD}) ==="
    )

    flagged_pairs = []

    for i, feature_1 in enumerate(FEATURE_COLS):

        for feature_2 in FEATURE_COLS[i + 1:]:

            correlation = correlation_matrix.loc[
                feature_1,
                feature_2
            ]

            if abs(correlation) > MULTICOLLINEARITY_THRESHOLD:

                flagged_pairs.append(
                    (
                        feature_1,
                        feature_2,
                        correlation
                    )
                )

                print(
                    f"  {feature_1} <-> "
                    f"{feature_2}: "
                    f"{correlation:.3f}"
                )

    if not flagged_pairs:
        print(
            "  None found. "
            "No feature pairs exceed the threshold."
        )

    print(
        f"\nSaved feature correlation matrix -> "
        f"{FEATURE_CORR_OUTPUT}"
    )

    return correlation_matrix


# ============================================================
# 5. Feature-to-Raw OHLCV Correlation
# ============================================================

def compute_feature_vs_ohlcv_correlation(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate correlations between engineered features
    and raw OHLCV market variables.
    """

    correlation_matrix = (
        df[FEATURE_COLS + OHLCV_COLS]
        .corr(method="pearson")
        .loc[FEATURE_COLS, OHLCV_COLS]
    )

    correlation_matrix.to_csv(
        FEATURE_OHLCV_CORR_OUTPUT
    )

    print(
        "\n=== Engineered Feature-to-Raw OHLCV "
        "Correlation ==="
    )

    print(
        correlation_matrix.round(3)
    )

    print(
        "\nInterpretation:"
    )

    print(
        "Lower correlation indicates that an engineered "
        "feature is not simply a linear duplicate of the "
        "corresponding raw OHLCV variables."
    )

    print(
        "However, low correlation alone does not establish "
        "predictive usefulness."
    )

    print(
        f"\nSaved feature-vs-OHLCV correlation matrix -> "
        f"{FEATURE_OHLCV_CORR_OUTPUT}"
    )

    return correlation_matrix


# ============================================================
# 6. Plot Feature Correlation Heatmap
# ============================================================

def plot_feature_correlation_heatmap(
    correlation_matrix: pd.DataFrame
) -> None:
    """Create and save the engineered feature correlation heatmap."""

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    image = ax.imshow(
        correlation_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    # X-axis
    ax.set_xticks(
        range(len(correlation_matrix.columns))
    )

    ax.set_xticklabels(
        correlation_matrix.columns,
        rotation=45,
        ha="right"
    )

    # Y-axis
    ax.set_yticks(
        range(len(correlation_matrix.index))
    )

    ax.set_yticklabels(
        correlation_matrix.index
    )

    # Add correlation values
    for i in range(
        len(correlation_matrix.index)
    ):

        for j in range(
            len(correlation_matrix.columns)
        ):

            value = correlation_matrix.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=9
            )

    ax.set_title(
        "Phase 2 — Engineered Feature Correlation Matrix"
    )

    colorbar = fig.colorbar(
        image,
        ax=ax
    )

    colorbar.set_label(
        "Pearson Correlation"
    )

    fig.tight_layout()

    fig.savefig(
        HEATMAP_OUTPUT,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"\nSaved correlation heatmap -> "
        f"{HEATMAP_OUTPUT}"
    )


# ============================================================
# 7. Main Pipeline
# ============================================================

def main() -> None:

    print("=" * 60)
    print(
        "PHASE 2 — ENGINEERED FEATURE "
        "CORRELATION & REDUNDANCY ANALYSIS"
    )
    print("=" * 60)

    # Load dataset
    df = load_data()

    # Validate structure
    validate_columns(df)

    # Check missing values
    check_feature_missing_values(df)

    # Feature-to-feature correlation
    feature_correlation = (
        compute_feature_correlation(df)
    )

    # Feature-to-raw OHLCV correlation
    compute_feature_vs_ohlcv_correlation(df)

    # Feature correlation heatmap
    plot_feature_correlation_heatmap(
        feature_correlation
    )

    print("\n" + "=" * 60)
    print("Phase 2 correlation analysis complete.")
    print("=" * 60)

    print("\nGenerated files:")
    print(
        f"  1. {FEATURE_CORR_OUTPUT}"
    )
    print(
        f"  2. {FEATURE_OHLCV_CORR_OUTPUT}"
    )
    print(
        f"  3. {HEATMAP_OUTPUT}"
    )


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    main()