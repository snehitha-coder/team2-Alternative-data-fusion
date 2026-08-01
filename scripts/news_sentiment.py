import pandas as pd
from transformers import pipeline

# Load FinBERT
classifier = pipeline(
    "text-classification",
    model="ProsusAI/finbert"
)

# Read news data
df = pd.read_csv("results/aligned_news.csv")

# Predict sentiment for each headline
# for headline in df["Headline"]:
#     result = classifier(headline)
#     print(headline)
#     print(result)
#     print()

sentiments = []
scores = []

# Predict sentiment for each headline
for headline in df["Headline"]:

    result = classifier(headline)[0]

    sentiments.append(result["label"])
    scores.append(result["score"])

# -------------------------------------
# Add sentiment and score columns
# -------------------------------------

df["Sentiment"] = sentiments
df["Score"] = scores

# -------------------------------------
# Convert sentiment into numerical values
#
# Positive -> +score
# Negative -> -score
# Neutral  -> 0
# -------------------------------------

def get_final_score(row):

    if row["Sentiment"] == "positive":
        return row["Score"]

    elif row["Sentiment"] == "negative":
        return -row["Score"]

    else:
        return 0


df["Final_Score"] = df.apply(get_final_score, axis=1)

# -------------------------------------
# Save the sentiment results
# -------------------------------------

df.to_csv(
    "results/sentiment_news.csv",
    index=False
)

# -------------------------------------
# Display the first few rows
# -------------------------------------

print("\nSentiment analysis completed successfully!\n")
print("Total rows processed:", len(df))
print(df)