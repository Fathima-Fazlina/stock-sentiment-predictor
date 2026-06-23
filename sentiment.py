import pandas as pd
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import pipeline
import torch
import os

# ─────────────────────────────────────────
# 1. Load FinBERT Model
# ─────────────────────────────────────────

def load_finbert():
    print("Loading FinBERT model (first run downloads ~420MB)...")
    tokenizer = BertTokenizer.from_pretrained("ProsusAI/finbert")
    model = BertForSequenceClassification.from_pretrained("ProsusAI/finbert")

    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1,  # GPU if available
        truncation=True,
        max_length=512,
    )
    print("FinBERT loaded successfully.")
    return sentiment_pipeline


# ─────────────────────────────────────────
# 2. Score a Single Headline
# ─────────────────────────────────────────

def score_to_number(label, score):
    """
    Convert FinBERT output to a numeric score:
      positive →  +score  (e.g. +0.92)
      negative →  -score  (e.g. -0.87)
      neutral  →   0.0
    """
    if label == "positive":
        return score
    elif label == "negative":
        return -score
    else:
        return 0.0


# ─────────────────────────────────────────
# 3. Run Sentiment on All Headlines
# ─────────────────────────────────────────

def analyze_sentiment(news_df, pipeline_model):
    print(f"Analyzing sentiment for {len(news_df)} headlines...")
    results = []

    for i, row in news_df.iterrows():
        headline = str(row["headline"])

        # Skip empty or very short headlines
        if len(headline.strip()) < 5:
            results.append(0.0)
            continue

        try:
            output = pipeline_model(headline)[0]
            score = score_to_number(output["label"], output["score"])
        except Exception as e:
            print(f"Error on row {i}: {e}")
            score = 0.0

        results.append(score)

    news_df = news_df.copy()
    news_df["sentiment_score"] = results
    return news_df


# ─────────────────────────────────────────
# 4. Aggregate by Date
# ─────────────────────────────────────────

def aggregate_by_date(news_df):
    """
    Multiple headlines per day → average sentiment score per day.
    """
    news_df["Date"] = pd.to_datetime(news_df["Date"])
    daily = (
        news_df.groupby("Date")["sentiment_score"]
        .mean()
        .reset_index()
    )
    daily.columns = ["Date", "sentiment_score"]
    daily = daily.sort_values("Date")
    print(f"Aggregated to {len(daily)} daily sentiment scores.")
    return daily


# ─────────────────────────────────────────
# 5. Visualise Sentiment (optional check)
# ─────────────────────────────────────────

def print_sentiment_summary(daily_df):
    positive_days = (daily_df["sentiment_score"] > 0.1).sum()
    negative_days = (daily_df["sentiment_score"] < -0.1).sum()
    neutral_days  = len(daily_df) - positive_days - negative_days

    print("\n--- Sentiment Summary ---")
    print(f"Positive days : {positive_days}")
    print(f"Negative days : {negative_days}")
    print(f"Neutral days  : {neutral_days}")
    print(f"\nSample scores:")
    print(daily_df.tail(10).to_string(index=False))


# ─────────────────────────────────────────
# 6. Run it
# ─────────────────────────────────────────

if __name__ == "__main__":
    COMPANY = "Apple"
    NEWS_FILE = f"data/{COMPANY}_news.csv"

    if not os.path.exists(NEWS_FILE):
        print(f"News file not found: {NEWS_FILE}")
        print("Run data_collection.py first.")
        exit()

    # Load raw headlines
    news_df = pd.read_csv(NEWS_FILE, parse_dates=["Date"])
    print(f"Loaded {len(news_df)} headlines.")

    # Load FinBERT and score
    finbert = load_finbert()
    scored_df = analyze_sentiment(news_df, finbert)

    # Aggregate to daily
    daily_df = aggregate_by_date(scored_df)

    # Save full scored file
    scored_df.to_csv(f"data/{COMPANY}_sentiment_raw.csv", index=False)
    print(f"Saved raw scored headlines to data/{COMPANY}_sentiment_raw.csv")

    # Save daily aggregated file (used by preprocessing.py)
    daily_df.to_csv(f"data/{COMPANY}_sentiment.csv", index=False)
    print(f"Saved daily sentiment to data/{COMPANY}_sentiment.csv")

    print_sentiment_summary(daily_df)