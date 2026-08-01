import pandas as pd

# Read daily sentiment file
sentiment_df = pd.read_csv("results/daily_sentiment.csv")

# Read event days file
events_df = pd.read_csv("data/event_days.csv")

# Convert dates
sentiment_df["Trading_Date"] = pd.to_datetime(sentiment_df["Trading_Date"])
events_df["Trading_Date"] = pd.to_datetime(events_df["Trading_Date"])

# Merge events
final_df = sentiment_df.merge(
    events_df,
    on="Trading_Date",
    how="left"
)

# Replace empty events
final_df["Event"] = final_df["Event"].fillna("None")

# Save final result
final_df.to_csv("results/daily_sentiment_with_events.csv", index=False)

print("Event column added successfully!")
print(final_df.head())