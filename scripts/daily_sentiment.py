import pandas as pd

# ----------------------------------
# Read sentiment news data
# ----------------------------------

df = pd.read_csv("results/sentiment_news.csv")

# ----------------------------------
# Group the data by Trading_Date
# and calculate the average sentiment
# ----------------------------------

daily_sentiment = (
    df.groupby("Trading_Date")["Final_Score"]
    .mean()
    .reset_index()
)

# ----------------------------------
# Rename the column
# ----------------------------------

daily_sentiment.rename(
    columns={"Final_Score": "Daily_Sentiment"},
    inplace=True
)

# ----------------------------------
# Save the file
# ----------------------------------

daily_sentiment.to_csv(
    "results/daily_sentiment.csv",
    index=False
)

# ----------------------------------
# Display the output
# ----------------------------------

print("\nDaily sentiment scores created successfully!\n")
print("Total rows:", len(daily_sentiment))
print(daily_sentiment)