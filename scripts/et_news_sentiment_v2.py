"""
Experiment B - Optimized FinBERT Sentiment

Input:
    results/et_news_prepared.csv

Output:
    results/et_news_sentiment.csv

Model:
    ProsusAI/finbert

Sentiment score:
    Positive probability - Negative probability
"""

import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "results/et_news_sampled20.csv"
OUTPUT_FILE = "results/et_news_sentiment.csv"

MODEL_NAME = "ProsusAI/finbert"

# Start with 64 for CPU.
# If your computer has plenty of RAM, you can try 128.
BATCH_SIZE = 16

MAX_LENGTH = 128

# Progress display
PROGRESS_EVERY = 160

# Save temporary checkpoint every N rows
CHECKPOINT_EVERY = 2000
CHECKPOINT_FILE = "results/et_news_sentiment_checkpoint.csv"



# ============================================================
# CLEAN HEADLINE
# ============================================================

def clean_headline(text):

    if pd.isna(text):
        return ""

    text = str(text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# LOAD DATA
# ============================================================

def load_news():

    print("\n" + "=" * 60)
    print("EXPERIMENT B - OPTIMIZED FINBERT")
    print("=" * 60)

    if not os.path.exists(INPUT_FILE):

        print(f"\nERROR: File not found:")
        print(INPUT_FILE)

        print("\nRun:")
        print("python scripts/prepare_et_news.py")

        sys.exit(1)

    print(f"\nLoading:")
    print(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    print(f"Rows loaded: {len(df):,}")

    required = [
        "Date",
        "Trading_Date",
        "Headline",
        "Headline link",
        "Archive"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:

        print("\nERROR - Missing columns:")
        print(missing)

        sys.exit(1)

    df["Headline"] = df["Headline"].apply(clean_headline)

    df = df[
        df["Headline"].str.len() > 0
    ].copy()

    df.reset_index(drop=True, inplace=True)

    print(f"Rows after cleaning: {len(df):,}")

    return df


# ============================================================
# LOAD FINBERT
# ============================================================

def load_finbert():

    print("\n" + "-" * 60)
    print("LOADING FINBERT")
    print("-" * 60)

    print(f"Model: {MODEL_NAME}")

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print("Device: CUDA GPU")

        # GPU can normally handle larger batches.
        # Override only if user has not manually changed it.
        effective_batch_size = 128

    else:

        device = torch.device("cpu")

        print("Device: CPU")

        effective_batch_size = BATCH_SIZE

    print(f"Batch size: {effective_batch_size}")
    print(f"Maximum tokens: {MAX_LENGTH}")

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print("Loading FinBERT model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    model.to(device)

    model.eval()

    # --------------------------------------------------------
    # Determine label indexes ONCE.
    # --------------------------------------------------------

    id2label = model.config.id2label

    positive_index = None
    negative_index = None
    neutral_index = None

    for idx, label in id2label.items():

        label = label.lower()

        if "positive" in label:
            positive_index = int(idx)

        elif "negative" in label:
            negative_index = int(idx)

        elif "neutral" in label:
            neutral_index = int(idx)

    if (
        positive_index is None
        or negative_index is None
        or neutral_index is None
    ):
        raise RuntimeError(
            "Could not determine FinBERT label mapping."
        )

    print("\nLabel mapping:")
    print(f"Positive index: {positive_index}")
    print(f"Negative index: {negative_index}")
    print(f"Neutral index:  {neutral_index}")

    print("\nFinBERT loaded successfully.")

    return (
        tokenizer,
        model,
        device,
        effective_batch_size,
        positive_index,
        negative_index,
        neutral_index
    )


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    original_df,
    positive,
    negative,
    neutral,
    labels,
    processed
):

    checkpoint = original_df.iloc[
        :processed
    ].copy()

    checkpoint["Positive_Prob"] = positive
    checkpoint["Negative_Prob"] = negative
    checkpoint["Neutral_Prob"] = neutral

    checkpoint["Sentiment_Score"] = (
        checkpoint["Positive_Prob"]
        - checkpoint["Negative_Prob"]
    )

    checkpoint["Sentiment"] = labels

    checkpoint.to_csv(
        CHECKPOINT_FILE,
        index=False
    )


# ============================================================
# RUN FINBERT
# ============================================================

def run_finbert(
    df,
    tokenizer,
    model,
    device,
    batch_size,
    positive_index,
    negative_index,
    neutral_index
):

    headlines = df["Headline"].tolist()

    total = len(headlines)

    positive_scores = []
    negative_scores = []
    neutral_scores = []
    sentiment_labels = []

    print("\n" + "-" * 60)
    print("RUNNING FINBERT")
    print("-" * 60)

    print(f"Total headlines: {total:,}")
    print(f"Batch size: {batch_size}")
    print(f"Max tokens: {MAX_LENGTH}")

    print("\nProcessing...\n")

    start_time = time.time()

    # --------------------------------------------------------
    # Inference mode is faster/lighter than normal training mode.
    # --------------------------------------------------------

    with torch.inference_mode():

        for start in range(
            0,
            total,
            batch_size
        ):

            end = min(
                start + batch_size,
                total
            )

            batch = headlines[start:end]

            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt"
            )

            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            outputs = model(**encoded)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )

            probabilities = (
                probabilities
                .cpu()
                .numpy()
            )

            batch_positive = probabilities[
                :, positive_index
            ]

            batch_negative = probabilities[
                :, negative_index
            ]

            batch_neutral = probabilities[
                :, neutral_index
            ]

            predictions = np.argmax(
                probabilities,
                axis=1
            )

            positive_scores.extend(
                batch_positive.tolist()
            )

            negative_scores.extend(
                batch_negative.tolist()
            )

            neutral_scores.extend(
                batch_neutral.tolist()
            )

            for prediction in predictions:

                label = model.config.id2label[
                    int(prediction)
                ]

                sentiment_labels.append(
                    label.lower()
                )

            processed = end

            # ------------------------------------------------
            # Progress information
            # ------------------------------------------------

            if (
                processed % PROGRESS_EVERY == 0
                or processed == total
            ):

                elapsed = time.time() - start_time

                rate = (
                    processed / elapsed
                    if elapsed > 0
                    else 0
                )

                remaining = total - processed

                eta_seconds = (
                    remaining / rate
                    if rate > 0
                    else 0
                )

                eta_minutes = eta_seconds / 60

                percentage = (
                    processed / total
                ) * 100

                print(
                    f"{processed:,}/{total:,} "
                    f"({percentage:5.1f}%) | "
                    f"{rate:,.1f} headlines/sec | "
                    f"ETA: {eta_minutes:.1f} min"
                )

            # ------------------------------------------------
            # Checkpoint
            # ------------------------------------------------

            if (
                processed % CHECKPOINT_EVERY == 0
                and processed < total
            ):

                save_checkpoint(
                    df,
                    positive_scores,
                    negative_scores,
                    neutral_scores,
                    sentiment_labels,
                    processed
                )

                print(
                    f"   Checkpoint saved at "
                    f"{processed:,} rows."
                )

    # --------------------------------------------------------
    # Add final results
    # --------------------------------------------------------

    df["Positive_Prob"] = positive_scores

    df["Negative_Prob"] = negative_scores

    df["Neutral_Prob"] = neutral_scores

    df["Sentiment_Score"] = (
        df["Positive_Prob"]
        - df["Negative_Prob"]
    )

    df["Sentiment"] = sentiment_labels

    total_time = time.time() - start_time

    print("\n" + "-" * 60)
    print("FINBERT PROCESSING COMPLETE")
    print("-" * 60)

    print(
        f"Total time: {total_time / 60:.2f} minutes"
    )

    print(
        f"Average speed: "
        f"{total / total_time:,.1f} headlines/sec"
    )

    return df


# ============================================================
# VALIDATION
# ============================================================

def validate(df):

    print("\n" + "-" * 60)
    print("VALIDATING RESULTS")
    print("-" * 60)

    # Probability sum
    probability_sum = (
        df["Positive_Prob"]
        + df["Negative_Prob"]
        + df["Neutral_Prob"]
    )

    error = np.max(
        np.abs(probability_sum - 1)
    )

    print(
        f"Maximum probability error: "
        f"{error:.10f}"
    )

    # Missing values
    columns = [
        "Positive_Prob",
        "Negative_Prob",
        "Neutral_Prob",
        "Sentiment_Score",
        "Sentiment"
    ]

    print("\nMissing values:")

    print(
        df[columns]
        .isna()
        .sum()
        .to_string()
    )

    # Sentiment distribution
    print("\nSentiment distribution:")

    print(
        df["Sentiment"]
        .value_counts()
        .to_string()
    )

    # Score statistics
    print("\nSentiment score statistics:")

    print(
        df["Sentiment_Score"]
        .describe()
        .to_string()
    )

    # Range
    print("\nSentiment score range:")

    print(
        f"Minimum: {df['Sentiment_Score'].min():.6f}"
    )

    print(
        f"Maximum: {df['Sentiment_Score'].max():.6f}"
    )


# ============================================================
# SHOW SAMPLE
# ============================================================

def show_sample(df):

    print("\n" + "-" * 60)
    print("SAMPLE RESULTS")
    print("-" * 60)

    columns = [
        "Date",
        "Trading_Date",
        "Headline",
        "Positive_Prob",
        "Negative_Prob",
        "Neutral_Prob",
        "Sentiment_Score",
        "Sentiment"
    ]

    print(
        df[columns]
        .head(10)
        .to_string(index=False)
    )


# ============================================================
# SAVE FINAL RESULT
# ============================================================

def save_final(df):

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "-" * 60)
    print("FINAL OUTPUT SAVED")
    print("-" * 60)

    print(f"\nFile:")
    print(OUTPUT_FILE)

    print(f"Rows: {len(df):,}")


# ============================================================
# MAIN
# ============================================================

def main():

    # Load data
    df = load_news()

    # Load FinBERT
    (
        tokenizer,
        model,
        device,
        batch_size,
        positive_index,
        negative_index,
        neutral_index
    ) = load_finbert()

    # Run sentiment
    df = run_finbert(
        df,
        tokenizer,
        model,
        device,
        batch_size,
        positive_index,
        negative_index,
        neutral_index
    )

    # Validate
    validate(df)

    # Display sample
    show_sample(df)

    # Save final CSV
    save_final(df)

    print("\n" + "=" * 60)
    print("EXPERIMENT B - FINBERT STAGE COMPLETE")
    print("=" * 60)

    print(
        "\nNext file:"
        "\nresults/et_news_sentiment.csv"
    )


if __name__ == "__main__":
    main()