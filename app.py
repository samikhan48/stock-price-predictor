import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="💰",
    layout="wide"
)

@st.cache_resource
def load_models():
    lr    = joblib.load('reg_model_linear.pkl')
    ridge = joblib.load('reg_model_ridge.pkl')
    svr   = joblib.load('reg_model_svr.pkl')
    sc_X  = joblib.load('reg_scaler_X.pkl')
    sc_y  = joblib.load('reg_scaler_y.pkl')

    with open('reg_feature_cols.json', 'r') as f:
        cols = json.load(f)

    return lr, ridge, svr, sc_X, sc_y, cols

model_lr, model_ridge, model_svr, scaler_X, scaler_y, feature_cols = load_models()

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.copy()
    loss = delta.copy()
    gain[gain < 0] = 0
    loss[loss > 0] = 0
    loss = loss.abs()
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def prepare_features(df):
    df['SMA_10'] = df['Close'].rolling(10).mean()
    df['SMA_20'] = df['Close'].rolling(20).mean()
    df['SMA_50'] = df['Close'].rolling(50).mean()
    df['Price_above_SMA10'] = (df['Close'] > df['SMA_10']).astype(int)
    df['Price_above_SMA20'] = (df['Close'] > df['SMA_20']).astype(int)
    df['Daily_Return']  = df['Close'].pct_change()
    df['Volatility_5']  = df['Daily_Return'].rolling(5).std()
    df['Volatility_10'] = df['Daily_Return'].rolling(10).std()
    df['RSI_14']        = compute_rsi(df['Close'])
    df['Momentum_5']    = df['Close'] - df['Close'].shift(5)
    df['Momentum_10']   = df['Close'] - df['Close'].shift(10)
    df['Volume_MA10']   = df['Volume'].rolling(10).mean()
    df['Volume_Spike']  = (df['Volume'] > df['Volume_MA10']).astype(int)
    df['Lag_1']         = df['Close'].shift(1)
    df['Lag_2']         = df['Close'].shift(2)
    df['Lag_5']         = df['Close'].shift(5)
    df['HL_Range']      = df['High'] - df['Low']
    df['HL_Range_MA5']  = df['HL_Range'].rolling(5).mean()
    df.dropna(inplace=True)
    return df

st.title("💰 Stock Price Predictor")
st.markdown("##### Predict tomorrow's exact closing price using ML Regression")
st.divider()

st.sidebar.header("⚙️ Settings")
ticker = st.sidebar.text_input("Stock Ticker", value="AAPL",
                                help="Try: AAPL, TSLA, MSFT, TCS.NS")
period = st.sidebar.selectbox("Data Period", ["1y", "2y", "3y"], index=1)
predict_btn = st.sidebar.button("🔮 Predict Price", use_container_width=True)

if predict_btn:
    with st.spinner("Fetching data and predicting..."):

        df = yf.download(ticker, period=period,
                         interval="1d", auto_adjust=True,
                         multi_level_index=False)

        if df.empty:
            st.error("❌ Invalid ticker symbol.")
        else:
            df = prepare_features(df)
            latest        = df[feature_cols].iloc[[-1]]
            latest_scaled = scaler_X.transform(latest)
            today_price   = float(df['Close'].iloc[-1])

            # Predictions
            pred_lr    = model_lr.predict(latest_scaled)[0]
            pred_ridge = model_ridge.predict(latest_scaled)[0]

            # SVR needs inverse transform
            pred_svr_scaled = model_svr.predict(latest_scaled)
            pred_svr = scaler_y.inverse_transform(
                pred_svr_scaled.reshape(-1, 1)
            )[0][0]

            # Direction arrows
            def arrow(pred, current):
                return "⬆️" if pred > current else "⬇️"

            # Display
            st.subheader(f"📊 Predictions for: {ticker.upper()}")
            st.markdown(f"**Today's Close:** `${today_price:.2f}`")
            st.divider()

            col1, col2, col3 = st.columns(3)

            with col1:
                diff = pred_lr - today_price
                st.metric("Linear Regression",
                          f"${pred_lr:.2f}",
                          f"{arrow(pred_lr, today_price)} {diff:+.2f}")

            with col2:
                diff = pred_ridge - today_price
                st.metric("🥇 Ridge Regression",
                          f"${pred_ridge:.2f}",
                          f"{arrow(pred_ridge, today_price)} {diff:+.2f}")

            with col3:
                diff = pred_svr - today_price
                st.metric("SVR",
                          f"${pred_svr:.2f}",
                          f"{arrow(pred_svr, today_price)} {diff:+.2f}")

            st.divider()

            # Price Chart
            st.subheader("📈 Price Chart (Last 60 Days)")
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(df['Close'].tail(60),   label='Close',  color='royalblue')
            ax.plot(df['SMA_10'].tail(60),  label='SMA 10', color='orange', linestyle='--')
            ax.plot(df['SMA_20'].tail(60),  label='SMA 20', color='red',    linestyle='--')
            ax.set_ylabel("Price ($)")
            ax.legend()
            ax.grid(alpha=0.3)
            st.pyplot(fig)

            # Model Comparison Table
            st.subheader("🏆 Model Performance (Training Metrics)")
            perf = pd.DataFrame({
                'Model'    : ['Linear Regression', 'Ridge Regression', 'SVR'],
                'MAE ($)'  : [3.22, 3.08, 3.14],
                'RMSE ($)' : [4.48, 4.25, 4.34],
                'R² Score' : [0.9411, 0.9469, 0.9447]
            })
            st.dataframe(perf, use_container_width=True, hide_index=True)

st.divider()
st.caption("⚠️ Educational purposes only. Not financial advice.")