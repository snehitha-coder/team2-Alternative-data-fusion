import pandas as pd
import re

# Read the news data
news = pd.read_csv("data/news.csv")

print(news)   # Check that the latest news.csv is being read

# Remove rows with missing headlines
news.dropna(subset=["Headline"], inplace=True)

# Remove extra spaces
news["Headline"] = news["Headline"].str.strip()

# Function to clean headlines
def clean_headline(text):
    return re.sub(r"[^\w\s.]", "", str(text))

# Clean headlines
news["Headline"] = news["Headline"].apply(clean_headline)

# Remove duplicate headlines AFTER cleaning
news.drop_duplicates(subset=["Headline"], inplace=True)

# Convert Date column
news["Date"] = pd.to_datetime(news["Date"])
news["Date"] = news["Date"].dt.strftime("%Y-%m-%d")

# Save cleaned data
news.to_csv("results/clean_news.csv", index=False)

print("\nNews headlines cleaned successfully!")
print(news)