"""Data download, features, training and model loading."""
from pathlib import Path

import joblib
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

MODEL_DIR = Path(__file__).parent / "models"
FEATURES = ["ret_1", "ret_2", "ret_5", "ma5_gap", "ma20_gap", "vol_10", "range", "vol_chg"]


def get_history(ticker, period="5y"):
    """Completed daily bars only (today's bar may still be forming)."""
    df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    if df.empty:
        return df
    today = pd.Timestamp.now(tz=df.index.tz).date()
    return df[df.index.date < today].dropna(subset=["Close"])


def make_features(df):
    close = df["Close"]
    ret = close.pct_change()
    out = pd.DataFrame(index=df.index)
    out["ret_1"] = ret
    out["ret_2"] = close.pct_change(2)
    out["ret_5"] = close.pct_change(5)
    out["ma5_gap"] = close / close.rolling(5).mean() - 1
    out["ma20_gap"] = close / close.rolling(20).mean() - 1
    out["vol_10"] = ret.rolling(10).std()
    out["range"] = (df["High"] - df["Low"]) / close
    out["vol_chg"] = df["Volume"] / df["Volume"].rolling(10).mean() - 1
    return out.replace([float("inf"), float("-inf")], 0).fillna({"vol_chg": 0})


def model_path(ticker):
    safe = "".join(c for c in ticker if c.isalnum() or c in ".-^=")
    return MODEL_DIR / f"{safe}.joblib"


def train(ticker):
    df = get_history(ticker)
    if len(df) < 250:
        raise ValueError(f"Not enough data for '{ticker}'. Check the symbol and your internet.")
    X = make_features(df)
    y = df["Close"].pct_change().shift(-1)  # next day's return
    data = X.assign(target=y).dropna()
    split = int(len(data) * 0.8)  # time-ordered split, no shuffling
    tr, te = data.iloc[:split], data.iloc[split:]

    model = RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=20, random_state=42)
    model.fit(tr[FEATURES], tr["target"])
    pred = model.predict(te[FEATURES])
    close = df.loc[te.index, "Close"]
    actual = close * (1 + te["target"])
    predicted = close * (1 + pred)

    bundle = {
        "model": model,
        "mae": mean_absolute_error(actual, predicted),
        "naive_mae": mean_absolute_error(actual, close),  # "tomorrow = today"
        "direction": float(((pred > 0) == (te["target"] > 0)).mean()),
        "test": pd.DataFrame({"Actual": actual, "Predicted": predicted}),
        "trained_to": df.index[-1].date(),
    }
    model.fit(data[FEATURES], data["target"])  # refit on everything
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, model_path(ticker))
    return bundle


def load(ticker):
    """Only load files you created: joblib/pickle files can run code."""
    path = model_path(ticker)
    return joblib.load(path) if path.exists() else None


if __name__ == "__main__":
    import sys

    for t in sys.argv[1:] or ["AAPL"]:
        b = train(t.upper())
        print(f"{t.upper()}: MAE {b['mae']:.2f} (baseline {b['naive_mae']:.2f})")
