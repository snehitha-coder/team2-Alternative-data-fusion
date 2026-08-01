import pandas as pd
import re

# Read the news data
news = pd.read_csv("data/news.csv")

# -------------------------------------
# Remove rows with missing headlines
# -------------------------------------
news.dropna(subset=["Headline"], inplace=True)

# -------------------------------------
# Remove duplicate headlines
# -------------------------------------
news.drop_duplicates(subset=["Headline"], inplace=True)

# -------------------------------------
# Remove extra spaces from headlines
# -------------------------------------
news["Headline"] = news["Headline"].str.strip()

# -------------------------------------
# Remove special characters
# Example:
# "TCS profits!!!" --> "TCS profits"
# -------------------------------------
def clean_headline(text):
    return re.sub(r"[^\w\s.]", "", str(text))


news["Headline"] = news["Headline"].apply(clean_headline)

# -------------------------------------
# Convert the Date column into
# YYYY-MM-DD format
# -------------------------------------
news["Date"] = pd.to_datetime(news["Date"])
news["Date"] = news["Date"].dt.strftime("%Y-%m-%d")

# -------------------------------------
# Save the cleaned news data
# -------------------------------------
news.to_csv("results/clean_news.csv", index=False)

print("News headlines cleaned successfully!")
print(news.head())