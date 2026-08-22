"""
Phase 2 — Microstructure Feature Engineering (merged/corrected version)
Team 2 · Alt-Data Fusion & SHAP Marginal Alpha

Fixes applied vs the two draft versions:
- volume_shock and parkinson_vol both now use shift(1) BEFORE the rolling
  window, so today's own value never feeds the baseline it's compared against.
- Raw OHLCV columns are kept in the output (useful for debugging/merging),
  alongside the engineered features.
- NaNs from the warm-up window are KEPT (not dropped) so the leakage audit
  can visibly confirm the first ~20 rows are NaN. Drop them later, right
  before feeding the model, not at the feature-generation stage.
"""

import pandas as pd
import numpy as np

ROLLING_WINDOW = 20


def load_ohlcv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    required = {"Date", "Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def add_intraday_range(df: pd.DataFrame) -> pd.DataFrame:
    # Known at close of day t itself -- no shift needed.
    df["intraday_range_pct"] = (df["High"] - df["Low"]) / df["Open"] * 100
    return df


def add_overnight_gap(df: pd.DataFrame) -> pd.DataFrame:
    previous_close = df["Close"].shift(1)
    df["overnight_gap_pct"] = (df["Open"] - previous_close) / previous_close * 100
    return df


def add_daily_return(df: pd.DataFrame) -> pd.DataFrame:
    df["daily_return"] = df["Close"].pct_change()
    return df


def add_volume_shock(df: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.DataFrame:
    # shift(1) BEFORE rolling -- today's volume excluded from its own baseline
    previous_volume = df["Volume"].shift(1)
    rolling_mean = previous_volume.rolling(window).mean()
    rolling_std = previous_volume.rolling(window).std()
    df["volume_shock"] = (df["Volume"] - rolling_mean) / rolling_std
    return df


def add_parkinson_volatility(df: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.DataFrame:
    log_high_low_sq = (np.log(df["High"] / df["Low"])) ** 2
    factor = 1 / (4 * np.log(2))
    # shift(1) here too -- otherwise today's own H/L range leaks into the
    # rolling average it's being compared against.
    df["parkinson_vol"] = np.sqrt(factor * log_high_low_sq.shift(1).rolling(window).mean())
    return df


def add_range_expansion(df: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.DataFrame:
    previous_range = df["intraday_range_pct"].shift(1)
    average_range = previous_range.rolling(window).mean()
    df["range_expansion"] = df["intraday_range_pct"] / average_range
    return df


def leakage_audit(df: pd.DataFrame, feature_columns: list[str]) -> None:
    print("\n========== PHASE 2 LEAKAGE AUDIT ==========\n")
    next_day_return = df["Close"].shift(-1) / df["Close"] - 1

    for col in feature_columns:
        corr = df[col].corr(next_day_return)
        flag = "  <-- review" if abs(corr) > 0.3 else ""
        print(f"{col:22s}: corr with next-day return = {corr:.4f}{flag}")

    print("\nMissing values per feature (should show ~window rows of NaN):")
    print(df[feature_columns].isna().sum())
    print("\nA correlation above 0.3 does NOT automatically mean leakage -- "
          "investigate manually before trusting it.")


def build_microstructure_features(input_path: str = "data/nifty50.csv",
                                   output_path: str = "results/microstructure_features.csv") -> None:
    df = load_ohlcv(input_path)

    df = add_intraday_range(df)
    df = add_overnight_gap(df)
    df = add_daily_return(df)
    df = add_volume_shock(df)
    df = add_parkinson_volatility(df)
    df = add_range_expansion(df)

    feature_columns = [
        "intraday_range_pct",
        "overnight_gap_pct",
        "daily_return",
        "volume_shock",
        "parkinson_vol",
        "range_expansion",
    ]

    leakage_audit(df, feature_columns)

    # Keep raw OHLCV alongside features -- useful for debugging and for
    # merging with results/daily_sentiment_with_events.csv in Phase 3.
    output = df[["Date", "Open", "High", "Low", "Close", "Volume"] + feature_columns].copy()
    output.to_csv(output_path, index=False)

    print("\n==================================")
    print("Microstructure features created successfully!")
    print(f"Rows: {len(output)}  |  Features: {len(feature_columns)}")
    print(f"Saved to: {output_path}")
    print("\nFirst 5 rows:")
    print(output.head())
    print(f"\nNote: first ~{ROLLING_WINDOW} rows contain NaNs from the rolling "
          "window warm-up. Drop these only right before model training, not here.")


if __name__ == "__main__":
    build_microstructure_features()
