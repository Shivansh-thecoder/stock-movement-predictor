import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="📈 Stock Movement Predictor", layout="wide")

st.title("📊 Stock Movement Direction Predictor")
st.write("This app predicts whether the **next day's closing price** of a stock will go **UP** or **DOWN** using your trained XGBoost model.")

try:
    model = joblib.load("backend/stock_model.pkl")
    st.success("✅ Model loaded successfully!")
except:
    st.error("⚠️ Could not find 'stock_model.pkl'. Please train the model first using main.py.")
    st.stop()

st.sidebar.header("Stock Settings")
ticker = st.sidebar.text_input("Enter Stock Symbol", value="RELIANCE.NS")
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2024-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("2025-01-01"))

if st.sidebar.button("Predict"):
    st.info(f"Fetching data for {ticker}...")

    data = yf.download(ticker, start=start_date, end=end_date)

    if data.empty:
        st.error("⚠️ No data found for this stock.")
        st.stop()

    def compute_RSI(series, period=14):
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        RS = gain / loss
        return 100 - (100 / (1 + RS))

    data['Return'] = data['Close'].pct_change()
    data['MA5'] = data['Close'].rolling(window=5).mean()
    data['MA20'] = data['Close'].rolling(window=20).mean()
    data['MA50'] = data['Close'].rolling(window=50).mean()
    data['Volatility'] = data['Return'].rolling(window=10).std()
    data['RSI'] = compute_RSI(data['Close'])
    data.dropna(inplace=True)

    X = data[['Return', 'MA5', 'MA20', 'MA50', 'Volatility', 'RSI']]

    latest_features = X.iloc[-1:].values
    prediction = model.predict(latest_features)[0]

    st.subheader(f"📊 Prediction for {ticker}")
    if prediction == 1:
        st.success("📈 The model predicts the next day's price will go **UP**.")
    else:
        st.error("📉 The model predicts the next day's price will go **DOWN**.")

    st.subheader("📈 Recent Stock Prices")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(data.index, data['Close'], color='crimson', label='Close Price')
    ax.set_title(f"{ticker} Closing Prices")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (INR)")
    ax.legend()
    st.pyplot(fig)

st.sidebar.header("Saved Visualizations")
if st.sidebar.checkbox("Show Saved Training Charts"):
    st.image("backend/reliance_stock_prices.png", caption="Reliance Stock Prices (2018–2025)", use_container_width=True)
    try:
        st.image("feature_importance.png", caption="Feature Importance", use_container_width=True)
    except:
        st.warning("Feature importance chart not found.")





