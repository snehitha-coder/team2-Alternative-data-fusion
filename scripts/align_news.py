import pandas as pd

# Read the cleaned news data
news = pd.read_csv("results/clean_news.csv")

# Read the NIFTY50 data
nifty = pd.read_csv("data/nifty50.csv")

# Convert Date columns into datetime format
news["Date"] = pd.to_datetime(news["Date"])
nifty["Date"] = pd.to_datetime(nifty["Date"])

# Get all trading dates
trading_dates = sorted(nifty["Date"].tolist())


# Carry-forward function
def carry_forward(news_date):

    for trading_day in trading_dates:

        # Same day or next available trading day
        if trading_day >= news_date:
            return trading_day

    return None


# Create a new column
news["Trading_Date"] = news["Date"].apply(carry_forward)

# Remove rows that couldn't be aligned
news.dropna(subset=["Trading_Date"], inplace=True)

# Save the file
news.to_csv("results/aligned_news.csv", index=False)

print("News aligned successfully!\n")
print(news)