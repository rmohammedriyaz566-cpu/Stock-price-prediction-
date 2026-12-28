# Live stock price prediction

## Run
    pip install -r requirements.txt
    streamlit run app.py

Enter a ticker (AAPL, RELIANCE.NS, TCS.BO) and press "Train / retrain model".
Train from the terminal instead: `python model.py AAPL TCS.NS`

## How it works
- yfinance supplies prices.
- A Random Forest predicts the next session's % change from recent returns,
  moving averages, volatility and volume.
- The model is saved to `models/<TICKER>.joblib` and loaded by the app.

Stock prices are very hard to predict. For learning only.
