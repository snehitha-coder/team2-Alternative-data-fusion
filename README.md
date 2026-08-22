# Team 2 - Alternative Data Fusion Project

# Phase 1 – News Sentiment Pipeline

## Objective

Generate a daily sentiment feature from financial news to augment the existing DCWRNN model.

## Steps Completed

- Cleaned financial news headlines.
- Aligned news to trading dates using carry-forward.
- Applied FinBERT sentiment analysis.
- Converted sentiment into numerical scores.
- Aggregated scores into a daily sentiment index.
- Tagged important market events (RBI Policy, Union Budget, Earnings).

## Outputs

- clean_news.csv
- aligned_news.csv
- sentiment_news.csv
- daily_sentiment.csv
- sentiment_with_events.csv

## Phase 2 — Microstructure Feature Correlation & Redundancy Analysis

Phase 2 evaluates the relationships among the engineered market features
and their linear association with raw OHLCV market variables.

### Analyses Performed

1. Engineered feature-to-feature Pearson correlation
2. Potential feature redundancy / multicollinearity analysis
3. Engineered feature-to-raw OHLCV correlation
4. Feature correlation heatmap

### Engineered Features

- `intraday_range_pct`
- `overnight_gap_pct`
- `daily_return`
- `volume_shock`
- `parkinson_vol`
- `range_expansion`

### Key Finding

The correlation analysis identified one feature pair above the
0.70 redundancy threshold:

`intraday_range_pct` ↔ `range_expansion` = **0.745**

The remaining engineered feature pairs were below the threshold.

This does not imply that either feature should be removed. Their
individual contribution will be evaluated in subsequent model-based
ablation experiments.

### Outputs

- `results/feature_correlation_matrix.csv`
- `results/feature_vs_ohlcv_correlation.csv`
- `results/feature_correlation_heatmap.png`
