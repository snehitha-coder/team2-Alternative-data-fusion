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

# Phase 3 — Experimental Comparison

## Objective

Evaluate the impact of news sentiment and microstructure features on the DCWRNN model.

## Experiments

| Experiment | Features                          |
| ---------- | --------------------------------- |
| A′         | Technical                         |
| B          | Technical + News                  |
| C′         | Technical + Microstructure        |
| D′         | Technical + News + Microstructure |

## Key Results

| Experiment |     MAE |    R² | Directional Accuracy | Strategy Return |   Sharpe |
| ---------- | ------: | ----: | -------------------: | --------------: | -------: |
| A′         | 2047.90 | -2.02 |               45.03% |          -4.26% |    -0.30 |
| B          | 1713.40 | -1.21 |               45.88% |          -2.54% |    -0.28 |
| C′         | 2046.51 | -1.85 |           **57.65%** |           3.37% |     0.49 |
| D′         | 2346.09 | -2.62 |               51.76% |       **5.52%** | **0.76** |

**Final test period:** 2024-01-08 to 2024-12-11 (171 samples).

## Key Finding

C′ achieved the highest directional accuracy, while D′ achieved the highest strategy return and Sharpe ratio.

Phase 4 will evaluate marginal feature contributions using SHAP.
![alt text](<WhatsApp Image 2026-09-09 at 10.58.36 PM.jpeg>)
