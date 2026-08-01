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
