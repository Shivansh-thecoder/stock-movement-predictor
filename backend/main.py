import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import seaborn as sns

def compute_RSI(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    RS = gain / loss
    return 100 - (100 / (1 + RS))

def prepare_features(df):
    df = df.copy()
    df['Return'] = df['Close'].pct_change()
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['MA50'] = df['Close'].rolling(window=50).mean()
    df['Volatility'] = df['Return'].rolling(window=10).std()
    df['RSI'] = compute_RSI(df['Close'])
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df.dropna(inplace=True)
    return df

print("Downloading stock data...")
data = yf.download('RELIANCE.NS', start='2018-01-01', end='2025-01-01')

if data.empty:
    raise ValueError("No stock data fetched. Check your internet or ticker symbol.")

data = prepare_features(data)

X = data[['Return', 'MA5', 'MA20', 'MA50', 'Volatility', 'RSI']]
y = data['Target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.01,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.7,
    random_state=42,
    reg_lambda=0.1,
    gamma=1,
    verbosity=0
)

print(" Training model...")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n Model Evaluation:")
print(f"Accuracy: {acc:.3f}")
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

joblib.dump(model, "stock_model.pkl")
print("\n Model saved as 'stock_model.pkl'")

print("\n Plotting results...")

plt.figure(figsize=(12, 6))
plt.plot(data.index, data['Close'], color='crimson', label='Close Price')
plt.title('Reliance Stock Prices (2018–2025)')
plt.xlabel('Date')
plt.ylabel('Price (INR)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reliance_stock_prices.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n Saved all visualizations:")
print(" - reliance_stock_prices.png")






