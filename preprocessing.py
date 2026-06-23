import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

# ─────────────────────────────────────────
# 1. Load & Clean Stock Data
# ─────────────────────────────────────────

def load_stock_data(ticker="AAPL"):
    filepath = f"data/{ticker}_stock.csv"
    df = pd.read_csv(filepath, index_col="Date", parse_dates=True)
    df = df.dropna()
    df = df.sort_index()
    print(f"Loaded {len(df)} rows of stock data.")
    return df


# ─────────────────────────────────────────
# 2. Load & Aggregate News Sentiment
# ─────────────────────────────────────────

def load_sentiment_data(company="Apple"):
    filepath = f"data/{company}_sentiment.csv"
    if not os.path.exists(filepath):
        print("Sentiment file not found. Run sentiment.py first.")
        return None

    df = pd.read_csv(filepath, parse_dates=["Date"])
    df = df.groupby("Date")["sentiment_score"].mean().reset_index()
    df = df.set_index("Date")
    df.index = pd.to_datetime(df.index)
    print(f"Loaded sentiment scores for {len(df)} dates.")
    return df


# ─────────────────────────────────────────
# 3. Merge Stock + Sentiment
# ─────────────────────────────────────────

def merge_data(stock_df, sentiment_df=None):
    if sentiment_df is not None:
        df = stock_df.join(sentiment_df, how="left")
        df["sentiment_score"] = df["sentiment_score"].fillna(0)  # neutral if no news
    else:
        df = stock_df.copy()
        df["sentiment_score"] = 0.0
    return df


# ─────────────────────────────────────────
# 4. Normalize Features
# ─────────────────────────────────────────

def scale_data(df):
    feature_cols = ["Close", "Volume", "sentiment_score"]
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[feature_cols])
    scaled_df = pd.DataFrame(scaled, columns=feature_cols, index=df.index)

    # Save scaler for inverse transform later (to get real prices back)
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    print("Scaler saved to models/scaler.pkl")
    return scaled_df, scaler


# ─────────────────────────────────────────
# 5. Create Sliding Window Sequences
# ─────────────────────────────────────────

def create_sequences(scaled_df, window=60):
    """
    For each day, use the past `window` days as input (X)
    and the next day's Close price as target (y).
    """
    data = scaled_df.values
    X, y = [], []

    for i in range(window, len(data)):
        X.append(data[i - window:i])   # 60 days of features
        y.append(data[i, 0])           # next day's Close (index 0)

    X = np.array(X)
    y = np.array(y)
    print(f"Created {len(X)} sequences of window size {window}.")
    return X, y


# ─────────────────────────────────────────
# 6. Train / Test Split
# ─────────────────────────────────────────

def split_data(X, y, test_ratio=0.2):
    split = int(len(X) * (1 - test_ratio))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"Train: {len(X_train)} samples | Test: {len(X_test)} samples")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────
# 7. Run it
# ─────────────────────────────────────────

if __name__ == "__main__":
    TICKER = "AAPL"
    COMPANY = "Apple"
    WINDOW = 60

    stock_df = load_stock_data(ticker=TICKER)
    sentiment_df = load_sentiment_data(company=COMPANY)
    merged_df = merge_data(stock_df, sentiment_df)
    scaled_df, scaler = scale_data(merged_df)
    X, y = create_sequences(scaled_df, window=WINDOW)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Save for use in training
    np.save("data/X_train.npy", X_train)
    np.save("data/X_test.npy", X_test)
    np.save("data/y_train.npy", y_train)
    np.save("data/y_test.npy", y_test)
    print("\nAll arrays saved to data/")

    print(f"\nInput shape : {X_train.shape}")
    print(f"  → (samples, timesteps, features)")
    print(f"  → ({X_train.shape[0]}, {X_train.shape[1]}, {X_train.shape[2]})")