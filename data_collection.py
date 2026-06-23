import yfinance as yf
import pandas as pd
import requests
import os
from dotenv import load_dotenv
from datetime import datetime, timedelta

load_dotenv()
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

# ─────────────────────────────────────────
# 1. Stock Price Data
# ─────────────────────────────────────────

def fetch_stock_data(ticker="AAPL", period="2y"):
    """
    Fetch historical stock price data using yfinance.
    period options: 1mo, 3mo, 6mo, 1y, 2y, 5y
    """
    print(f"Fetching stock data for {ticker}...")
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)

    # Keep only useful columns
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.index = pd.to_datetime(df.index).tz_localize(None)  # remove timezone
    df.index.name = "Date"

    # Save to CSV
    filepath = f"data/{ticker}_stock.csv"
    df.to_csv(filepath)
    print(f"Saved {len(df)} rows to {filepath}")
    return df


# ─────────────────────────────────────────
# 2. News Headlines
# ─────────────────────────────────────────

def fetch_news_headlines(query="Apple stock", days_back=30):
    """
    Fetch recent news headlines from NewsAPI.
    Free plan allows up to 30 days back.
    """
    print(f"Fetching news for: '{query}'...")

    end_date = datetime.today()
    start_date = end_date - timedelta(days=days_back)

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "from": start_date.strftime("%Y-%m-%d"),
        "to": end_date.strftime("%Y-%m-%d"),
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 100,
        "apiKey": NEWS_API_KEY,
    }

    response = requests.get(url, params=params)
    data = response.json()

    if data["status"] != "ok":
        print("NewsAPI error:", data.get("message"))
        return pd.DataFrame()

    articles = data["articles"]
    records = []
    for article in articles:
        records.append({
            "Date": article["publishedAt"][:10],  # keep only date part
            "headline": article["title"],
            "source": article["source"]["name"],
        })

    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    filepath = f"data/{query.split()[0]}_news.csv"
    df.to_csv(filepath, index=False)
    print(f"Saved {len(df)} headlines to {filepath}")
    return df


# ─────────────────────────────────────────
# 3. Run it
# ─────────────────────────────────────────

if __name__ == "__main__":
    # Change ticker to any stock you like: TSLA, GOOGL, MSFT etc.
    TICKER = "AAPL"
    COMPANY = "Apple stock"

    stock_df = fetch_stock_data(ticker=TICKER, period="2y")
    news_df = fetch_news_headlines(query=COMPANY, days_back=30)

    print("\n--- Stock Data Sample ---")
    print(stock_df.tail(5))

    print("\n--- News Sample ---")
    print(news_df.head(5))