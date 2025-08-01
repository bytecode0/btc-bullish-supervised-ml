# BTC Bullish Supervised ML

`btc-bullish-supervised-ml` is a supervised machine learning model trained to detect high-probability **long entries** on Bitcoin using real market behavior.

Unlike traditional indicator-based systems, this model was trained to answer a more meaningful question:
> **Will the Take Profit be reached before the Stop Loss?**

It uses a combination of price action features, trend indicators, momentum, volatility, and volume-derived signals. The output can be consumed in real-time with confidence filtering using `predict_proba`.

## 🔧 Requirements

- Python 3.10+
- scikit-learn
- pandas
- numpy
- joblib

Install dependencies:

```bash
pip install -r requirements.txt
```

## 🚀 Usage

1. Load the model and scaler:

```python
import joblib

model = joblib.load("model_supervised_tp_first.pkl")
scaler = joblib.load("scaler.pkl")
```

2. Prepare your live feature input (must match training format):

```python
# Assuming 'df' contains your last market data with all features calculated
X_live = scaler.transform(df[features].tail(1))
proba = model.predict_proba(X_live)[0][1]
pred = model.predict(X_live)[0]

if proba > 0.85 and pred == 1:
    print("✅ Long signal triggered.")
```

## 📁 Files

- `model_supervised_tp_first.pkl` → Trained RandomForestClassifier model
- `scaler.pkl` → MinMaxScaler used in training
- `requirements.txt` → Dependencies

## 🧠 Notes

- This model only predicts **bullish (long) entries**.
- Backtesting suggests optimal usage with TP: 1.5% and SL: 0.5%.
- Confidence filtering via `predict_proba` is key to profitability.

## 📄 License

MIT