"""
Prepare Economic Times news for Experiment B.

Input:
    data/economic_times_headlines_2023.csv
    data/economic_times_headlines_2024.csv
    data/nifty50.csv

Output:
    results/et_news_prepared.csv

The script:
1. Loads 2023 and 2024 ET headline files.
2. Standardizes columns and DD-MM-YYYY dates.
3. Removes empty/duplicate headlines.
4. Tags likely financial/market-relevant headlines.
5. Keeps relevant headlines only for the first B experiment.
6. Aligns publication dates to NIFTY trading dates.
   IMPORTANT: because the ET data has date but no publication time,
   same-day news is assigned to the NEXT trading day to avoid look-ahead.
7. Saves the prepared dataset for the FinBERT stage.

Do not modify the original ET CSV files.
"""

from pathlib import Path
import re
import pandas as pd


# -----------------------------
# Paths
# -----------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NEWS_FILES = [
    DATA_DIR / "economic_times_headlines_2023.csv",
    DATA_DIR / "economic_times_headlines_2024.csv",
]

NIFTY_FILE = DATA_DIR / "nifty50.csv"
OUTPUT_FILE = RESULTS_DIR / "et_news_prepared.csv"


# -----------------------------
# Financial/market relevance
# -----------------------------
# Broad terms intentionally include markets, companies, macroeconomics,
# banking, policy, earnings, corporate actions, etc.
FINANCIAL_TERMS = [
    r"\bstock(s)?\b",
    r"\bshare(s)?\b",
    r"\bequit(y|ies)\b",
    r"\bmarket(s)?\b",
    r"\bnifty\b",
    r"\bsensex\b",
    r"\bipo\b",
    r"\bshares?\b",
    r"\bstocks?\b",
    r"\bmutual fund(s)?\b",
    r"\bsebi\b",
    r"\brbi\b",
    r"\binterest rate(s)?\b",
    r"\binflation\b",
    r"\bgdp\b",
    r"\bearnings?\b",
    r"\bprofit(s)?\b",
    r"\bloss(es)?\b",
    r"\brevenue\b",
    r"\bdividend(s)?\b",
    r"\bmerger(s)?\b",
    r"\bacquisition(s)?\b",
    r"\bstake\b",
    r"\bfund(ing)?\b",
    r"\bdebt\b",
    r"\bbond(s)?\b",
    r"\bcredit\b",
    r"\bbank(ing)?\b",
    r"\bloans?\b",
    r"\bfinance\b",
    r"\bfinancial\b",
    r"\beconom(y|ic)\b",
    r"\bbudget\b",
    r"\btax(es)?\b",
    r"\b rupee\b",
    r"\brupee\b",
    r"\binr\b",
    r"\bforex\b",
    r"\bcurrency\b",
    r"\bcrude oil\b",
    r"\bgold prices?\b",
    r"\bcommodity\b",
    r"\bcorporate\b",
    r"\bcompany\b",
    r"\bcompanies\b",
    r"\bpsu\b",
    r"\bprivate sector\b",
    r"\btelecom\b",
    r"\bautomobile(s)?\b",
    r"\bpharma\b",
    r"\binsurance\b",
    r"\bstartup(s)?\b",
    r"\binvest(ment|or|ors)\b",
    r"\bportfolio\b",
    r"\btrade\b",
    r"\bexports?\b",
    r"\bimports?\b",
]

FINANCIAL_PATTERN = re.compile(
    "|".join(FINANCIAL_TERMS), flags=re.IGNORECASE
)

MARKET_URL_TERMS = (
    "/markets/",
    "/market/",
    "/stocks/",
    "/stock/",
    "/markets/stock-market",
    "/wealth/",
    "/mf/",
    "/mutual-funds/",
)


def clean_headline(text):
    """Normalize whitespace and remove obvious HTML-like noise."""
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_financial_news(headline, link):
    """Return True if headline/link indicates financial-market relevance."""
    headline = headline or ""
    link = (link or "").lower()

    if any(term in link for term in MARKET_URL_TERMS):
        return True

    return bool(FINANCIAL_PATTERN.search(headline))


def load_et_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    required = {"Date", "Headline", "Headline link"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {sorted(missing)}\n"
            f"Found columns: {list(df.columns)}"
        )

    return df[["Archive", "Date", "Headline", "Headline link"]].copy()


def main():
    print("=" * 60)
    print("EXPERIMENT B - ET NEWS PREPARATION")
    print("=" * 60)

    # -----------------------------
    # Load and combine
    # -----------------------------
    frames = []
    for path in NEWS_FILES:
        print(f"\nLoading: {path.name}")
        df = load_et_file(path)
        print(f"Rows: {len(df):,}")
        frames.append(df)

    news = pd.concat(frames, ignore_index=True)

    print(f"\nCombined rows: {len(news):,}")

    # -----------------------------
    # Clean dates/headlines
    # -----------------------------
    news["Date"] = pd.to_datetime(
        news["Date"],
        format="%d-%m-%Y",
        errors="coerce",
    )

    news["Headline"] = news["Headline"].map(clean_headline)
    news["Headline link"] = news["Headline link"].fillna("").astype(str)

    before_clean = len(news)

    news = news.dropna(subset=["Date"])
    news = news[news["Headline"].str.len() > 0].copy()

    # Exact duplicate removal.
    news = news.drop_duplicates(
        subset=["Date", "Headline"],
        keep="first",
    ).copy()

    print(f"Removed during basic cleaning: {before_clean - len(news):,}")
    print(f"Rows after cleaning/deduplication: {len(news):,}")

    # -----------------------------
    # Restrict to our experiment period
    # -----------------------------
    experiment_start = pd.Timestamp("2023-01-01")
    experiment_end = pd.Timestamp("2024-12-31")

    news = news[
        (news["Date"] >= experiment_start)
        & (news["Date"] <= experiment_end)
    ].copy()

    print(
        f"Rows in 2023-2024 period: {len(news):,}"
    )

    # -----------------------------
    # Relevance tagging
    # -----------------------------
    news["financial_relevant"] = [
        is_financial_news(h, u)
        for h, u in zip(news["Headline"], news["Headline link"])
    ]

    relevant = news[news["financial_relevant"]].copy()

    print("\nFinancial relevance:")
    print(f"Relevant:     {len(relevant):,}")
    print(f"Other:        {len(news) - len(relevant):,}")
    if len(news):
        print(f"Relevant %:   {100 * len(relevant) / len(news):.2f}%")

    # -----------------------------
    # Load NIFTY trading dates
    # -----------------------------
    if not NIFTY_FILE.exists():
        raise FileNotFoundError(f"Missing NIFTY file: {NIFTY_FILE}")

    nifty = pd.read_csv(NIFTY_FILE)

    if "Date" not in nifty.columns:
        raise ValueError(
            f"{NIFTY_FILE.name} must contain a Date column. "
            f"Found: {list(nifty.columns)}"
        )

    nifty_dates = pd.to_datetime(
        nifty["Date"],
        errors="coerce",
    ).dropna().dt.normalize()

    nifty_dates = pd.DatetimeIndex(sorted(nifty_dates.unique()))

    # Only trading dates in our experiment period.
    nifty_dates = nifty_dates[
        (nifty_dates >= experiment_start)
        & (nifty_dates <= experiment_end)
    ]

    if len(nifty_dates) == 0:
        raise ValueError("No NIFTY trading dates found in 2023-2024.")

    print(
        f"\nNIFTY trading dates available: "
        f"{nifty_dates.min().date()} -> {nifty_dates.max().date()}"
    )

    # -----------------------------
    # Align news to NEXT trading day
    # -----------------------------
    # Because the dataset provides only publication DATE, not publication TIME,
    # assigning news to the same trading day could use information published
    # after the market move. We therefore use the next available trading day.
    relevant = relevant.sort_values("Date").copy()

    trading_df = pd.DataFrame({"Trading_Date": nifty_dates})

    relevant = pd.merge_asof(
        relevant.sort_values("Date"),
        trading_df,
        left_on="Date",
        right_on="Trading_Date",
        direction="forward",
        allow_exact_matches=False,
    )

    # News after the final NIFTY trading date cannot be aligned.
    relevant = relevant.dropna(subset=["Trading_Date"]).copy()
    relevant["Trading_Date"] = pd.to_datetime(
        relevant["Trading_Date"]
    ).dt.normalize()

    # -----------------------------
    # Final columns
    # -----------------------------
    output = relevant[
        [
            "Date",
            "Trading_Date",
            "Headline",
            "Headline link",
            "Archive",
        ]
    ].copy()

    output = output.sort_values(
        ["Trading_Date", "Date", "Headline"]
    ).reset_index(drop=True)

    # -----------------------------
    # Save
    # -----------------------------
    output.to_csv(OUTPUT_FILE, index=False)

    # -----------------------------
    # Summary
    # -----------------------------
    print("\n" + "=" * 60)
    print("PREPARATION COMPLETE")
    print("=" * 60)
    print(f"Prepared headlines: {len(output):,}")
    print(f"Unique trading dates with news: {output['Trading_Date'].nunique():,}")

    if len(output):
        counts = output.groupby("Trading_Date").size()
        print(f"Average headlines/trading date: {counts.mean():.2f}")
        print(f"Median headlines/trading date:  {counts.median():.0f}")
        print(f"Maximum headlines/trading date: {counts.max():,}")
        print(
            f"News trading-date range: "
            f"{output['Trading_Date'].min().date()} -> "
            f"{output['Trading_Date'].max().date()}"
        )

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
