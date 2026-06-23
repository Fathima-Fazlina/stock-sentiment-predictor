import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import joblib
import yfinance as yf
import requests
import os
import torch
from dotenv import load_dotenv
from datetime import datetime, timedelta
from transformers import BertTokenizer, BertForSequenceClassification, pipeline
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

load_dotenv()
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

# ─────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────

st.set_page_config(
    page_title="Stock Sentiment Predictor",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Price Prediction & Sentiment Analysis")
st.markdown("*Powered by LSTM Deep Learning + FinBERT NLP*")
st.divider()

# ─────────────────────────────────────────
# Sidebar Inputs
# ─────────────────────────────────────────

st.sidebar.header("⚙️ Settings")

ticker = st.sidebar.text_input(
    "Stock Ticker", value="AAPL",
    help="e.g. AAPL, TSLA, GOOGL, MSFT"
).upper()

company = st.sidebar.text_input(
    "Company Name (for news)",
    value="Apple",
    help="Used to search news headlines"
)

period = st.sidebar.selectbox(
    "Historical Data Period",
    ["6mo", "1y", "2y"],
    index=2
)

window = 60  # must match training window

predict_btn = st.sidebar.button("🔮 Run Prediction", type="primary")

st.sidebar.divider()
st.sidebar.markdown("**How it works**")
st.sidebar.markdown("""
1. Fetches live stock data
2. Scores news with FinBERT
3. LSTM predicts next price
""")

# ─────────────────────────────────────────
# Load Model & Scaler (cached)
# ─────────────────────────────────────────

@st.cache_resource
def load_lstm_model():
    model = load_model("models/best_model.keras")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler

@st.cache_resource
def load_finbert():
    tokenizer = BertTokenizer.from_pretrained("ProsusAI/finbert")
    model = BertForSequenceClassification.from_pretrained("ProsusAI/finbert")
    pipe = pipeline(
        "sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1,
        truncation=True,
        max_length=512,
    )
    return pipe

# ─────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────

def fetch_stock(ticker, period):
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df

def fetch_news(company, days_back=30):
    end_date   = datetime.today()
    start_date = end_date - timedelta(days=days_back)
    url = "https://newsapi.org/v2/everything"
    params = {
        "q":        company,
        "from":     start_date.strftime("%Y-%m-%d"),
        "to":       end_date.strftime("%Y-%m-%d"),
        "language": "en",
        "sortBy":   "publishedAt",
        "pageSize": 50,
        "apiKey":   NEWS_API_KEY,
    }
    response = requests.get(url, params=params)
    data = response.json()
    if data.get("status") != "ok":
        return pd.DataFrame()
    records = [
        {"Date": a["publishedAt"][:10], "headline": a["title"]}
        for a in data["articles"]
    ]
    return pd.DataFrame(records)

def score_sentiment(news_df, finbert_pipe):
    scores = []
    for headline in news_df["headline"].astype(str):
        if len(headline.strip()) < 5:
            scores.append(0.0)
            continue
        try:
            out = finbert_pipe(headline)[0]
            if out["label"] == "positive":
                scores.append(out["score"])
            elif out["label"] == "negative":
                scores.append(-out["score"])
            else:
                scores.append(0.0)
        except:
            scores.append(0.0)
    news_df = news_df.copy()
    news_df["sentiment_score"] = scores
    return news_df

def get_daily_sentiment(news_df):
    news_df["Date"] = pd.to_datetime(news_df["Date"])
    return news_df.groupby("Date")["sentiment_score"].mean()

def prepare_sequences(stock_df, daily_sentiment, scaler, window=60):
    df = stock_df[["Close", "Volume"]].copy()
    df["sentiment_score"] = 0.0
    if daily_sentiment is not None:
        for date, score in daily_sentiment.items():
            if date in df.index:
                df.loc[date, "sentiment_score"] = score

    scaled = scaler.transform(df[["Close", "Volume", "sentiment_score"]])
    scaled_df = pd.DataFrame(scaled,
                             columns=["Close", "Volume", "sentiment_score"],
                             index=df.index)

    sequences, dates = [], []
    data = scaled_df.values
    for i in range(window, len(data)):
        sequences.append(data[i - window:i])
        dates.append(scaled_df.index[i])

    return np.array(sequences), dates

def inverse_price(value, scaler):
    dummy = np.zeros((1, 3))
    dummy[0, 0] = value
    return scaler.inverse_transform(dummy)[0, 0]

# ─────────────────────────────────────────
# Main App Logic
# ─────────────────────────────────────────

if predict_btn:
    try:
        model, scaler = load_lstm_model()
    except Exception as e:
        st.error(f"Could not load model: {e}")
        st.stop()

    # ── 1. Fetch Stock Data ──
    with st.spinner(f"Fetching stock data for {ticker}..."):
        stock_df = fetch_stock(ticker, period)

    if stock_df.empty:
        st.error("Could not fetch stock data. Check the ticker symbol.")
        st.stop()

    # ── 2. Fetch & Score News ──
    with st.spinner("Fetching news headlines..."):
        news_df = fetch_news(company, days_back=30)

    daily_sentiment = None
    scored_news_df  = pd.DataFrame()

    if not news_df.empty:
        with st.spinner("Running FinBERT sentiment analysis..."):
            finbert = load_finbert()
            scored_news_df  = score_sentiment(news_df, finbert)
            daily_sentiment = get_daily_sentiment(scored_news_df)

    # ── 3. Prepare Sequences & Predict ──
    with st.spinner("Running LSTM prediction..."):
        X, dates = prepare_sequences(stock_df, daily_sentiment, scaler, window)
        y_scaled = model.predict(X)
        y_pred   = [inverse_price(v, scaler) for v in y_scaled.flatten()]

    # ── 4. Layout: KPI Cards ──
    st.subheader(f"📊 {ticker} — Live Results")
    latest_actual    = stock_df["Close"].iloc[-1]
    latest_predicted = y_pred[-1]
    change_pct       = ((latest_predicted - latest_actual) / latest_actual) * 100
    avg_sentiment    = scored_news_df["sentiment_score"].mean() \
                       if not scored_news_df.empty else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Price",   f"${latest_actual:.2f}")
    col2.metric("Predicted Next",  f"${latest_predicted:.2f}",
                f"{change_pct:+.2f}%")
    col3.metric("Avg Sentiment",   f"{avg_sentiment:+.3f}",
                "positive" if avg_sentiment > 0 else "negative")
    col4.metric("Headlines Scored", len(scored_news_df))

    st.divider()

    # ── 5. Price Chart ──
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("📉 Price History + LSTM Predictions")
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=stock_df.index,
            y=stock_df["Close"],
            name="Actual Price",
            line=dict(color="#2196F3", width=2)
        ))
        fig.add_trace(go.Scatter(
            x=dates,
            y=y_pred,
            name="LSTM Predicted",
            line=dict(color="#FF9800", width=2, dash="dash")
        ))
        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Price (USD)",
            hovermode="x unified",
            height=400,
            legend=dict(orientation="h", y=1.1)
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── 6. Sentiment Chart ──
    with col_right:
        st.subheader("🗞️ Daily Sentiment")
        if daily_sentiment is not None and len(daily_sentiment) > 0:
            sent_df = daily_sentiment.reset_index()
            sent_df.columns = ["Date", "Score"]
            sent_df["Color"] = sent_df["Score"].apply(
                lambda x: "Positive" if x > 0.1
                else "Negative" if x < -0.1 else "Neutral"
            )
            fig2 = px.bar(
                sent_df, x="Date", y="Score",
                color="Color",
                color_discrete_map={
                    "Positive": "#4CAF50",
                    "Negative": "#f44336",
                    "Neutral":  "#9E9E9E"
                },
                height=400
            )
            fig2.update_layout(
                showlegend=True,
                xaxis_title="Date",
                yaxis_title="Sentiment Score"
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No sentiment data available.")

    st.divider()

    # ── 7. Recent Headlines Table ──
    if not scored_news_df.empty:
        st.subheader("📰 Recent Headlines & Sentiment")
        display_df = scored_news_df[["Date", "headline", "sentiment_score"]].copy()
        display_df = display_df.sort_values("Date", ascending=False).head(15)
        display_df.columns = ["Date", "Headline", "Sentiment Score"]
        display_df["Sentiment Score"] = display_df["Sentiment Score"].round(3)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.success("✅ Prediction complete!")

else:
    # ── Default landing screen ──
    st.info("👈 Enter a stock ticker in the sidebar and click **Run Prediction**")

    col1, col2, col3 = st.columns(3)
    col1.markdown("### 🧠 Deep Learning\nStackedLSTM trained on 2 years of price data")
    col2.markdown("### 📰 NLP Sentiment\nFinBERT scores financial news headlines")
    col3.markdown("### 📊 Live Data\nyfinance + NewsAPI for real-time results")