import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import os

# ─────────────────────────────────────────
# 1. Load Predictions
# ─────────────────────────────────────────

def load_predictions():
    df = pd.read_csv("data/predictions.csv")
    print(f"Loaded {len(df)} predictions.")
    return df


# ─────────────────────────────────────────
# 2. Calculate Metrics
# ─────────────────────────────────────────

def evaluate_metrics(df):
    actual    = df["Actual"].values
    predicted = df["Predicted"].values

    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae  = mean_absolute_error(actual, predicted)
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100  # %

    print("\n─── Model Evaluation Metrics ───")
    print(f"  RMSE : ${rmse:.2f}  (avg error in dollars)")
    print(f"  MAE  : ${mae:.2f}  (mean absolute error)")
    print(f"  MAPE : {mape:.2f}% (mean absolute % error)")
    print("────────────────────────────────")
    return rmse, mae, mape


# ─────────────────────────────────────────
# 3. Plot Predicted vs Actual
# ─────────────────────────────────────────

def plot_predictions(df, ticker="AAPL"):
    actual    = df["Actual"].values
    predicted = df["Predicted"].values
    x         = np.arange(len(actual))

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle(f"{ticker} — LSTM Stock Price Prediction", fontsize=16, fontweight="bold")

    # ── Top chart: full prediction vs actual ──
    axes[0].plot(x, actual,    label="Actual Price",    color="#2196F3", linewidth=2)
    axes[0].plot(x, predicted, label="Predicted Price", color="#FF9800",
                 linewidth=2, linestyle="--")
    axes[0].fill_between(x, actual, predicted, alpha=0.1, color="#9C27B0")
    axes[0].set_title("Actual vs Predicted Stock Price (Test Set)")
    axes[0].set_xlabel("Trading Days")
    axes[0].set_ylabel("Price (USD)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # ── Bottom chart: prediction error per day ──
    error = actual - predicted
    colors = ["#f44336" if e < 0 else "#4CAF50" for e in error]
    axes[1].bar(x, error, color=colors, alpha=0.7)
    axes[1].axhline(y=0, color="black", linewidth=0.8, linestyle="-")
    axes[1].set_title("Prediction Error per Day  (green = underestimated, red = overestimated)")
    axes[1].set_xlabel("Trading Days")
    axes[1].set_ylabel("Error (USD)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("models/evaluation_plot.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Plot saved to models/evaluation_plot.png")


# ─────────────────────────────────────────
# 4. Plot Full Price History + Prediction
# ─────────────────────────────────────────

def plot_full_history(ticker="AAPL"):
    stock_df = pd.read_csv(f"data/{ticker}_stock.csv",
                           index_col="Date", parse_dates=True)
    pred_df  = pd.read_csv("data/predictions.csv")

    actual_prices = stock_df["Close"].values
    pred_prices   = pred_df["Predicted"].values

    # Align predictions to the end of the price history
    full_x    = np.arange(len(actual_prices))
    pred_start = len(actual_prices) - len(pred_prices)
    pred_x    = np.arange(pred_start, len(actual_prices))

    plt.figure(figsize=(16, 6))
    plt.plot(full_x, actual_prices,
             label="Full Price History", color="#2196F3", linewidth=1.5)
    plt.plot(pred_x, pred_prices,
             label="LSTM Predictions",  color="#FF5722",
             linewidth=2, linestyle="--")
    plt.axvline(x=pred_start, color="gray",
                linestyle=":", linewidth=1.5, label="Train/Test Split")
    plt.title(f"{ticker} — 2 Year Price History with LSTM Predictions")
    plt.xlabel("Trading Days")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("models/full_history_plot.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Full history plot saved to models/full_history_plot.png")


# ─────────────────────────────────────────
# 5. Sentiment Impact Summary
# ─────────────────────────────────────────

def sentiment_summary():
    sentiment_file = "data/Apple_sentiment.csv"
    if not os.path.exists(sentiment_file):
        print("No sentiment file found — skipping sentiment summary.")
        return

    df = pd.read_csv(sentiment_file, parse_dates=["Date"])
    positive = (df["sentiment_score"] > 0.1).sum()
    negative = (df["sentiment_score"] < -0.1).sum()
    neutral  = len(df) - positive - negative

    print("\n─── Sentiment Feature Summary ───")
    print(f"  Positive days : {positive}")
    print(f"  Negative days : {negative}")
    print(f"  Neutral days  : {neutral}")
    print(f"  Avg score     : {df['sentiment_score'].mean():.3f}")
    print("─────────────────────────────────")

    # Plot sentiment over time
    plt.figure(figsize=(14, 4))
    colors = ["#4CAF50" if s > 0.1 else "#f44336"
              if s < -0.1 else "#9E9E9E"
              for s in df["sentiment_score"]]
    plt.bar(df["Date"], df["sentiment_score"], color=colors, alpha=0.8)
    plt.axhline(y=0, color="black", linewidth=0.8)
    plt.title("Daily News Sentiment Score (FinBERT)")
    plt.xlabel("Date")
    plt.ylabel("Sentiment Score")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("models/sentiment_plot.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Sentiment plot saved to models/sentiment_plot.png")


# ─────────────────────────────────────────
# 6. Run it
# ─────────────────────────────────────────

if __name__ == "__main__":
    TICKER = "AAPL"

    df = load_predictions()
    rmse, mae, mape = evaluate_metrics(df)
    plot_predictions(df, ticker=TICKER)
    plot_full_history(ticker=TICKER)
    sentiment_summary()

    print("\n✅ Evaluation complete!")
    print(f"   All plots saved to models/")