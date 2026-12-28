import streamlit as st
import yfinance as yf
import altair as alt
import model as m

st.set_page_config(page_title="Live stock predictor", page_icon="📈", layout="wide")
st.title("Live stock price prediction")

ticker = st.sidebar.text_input("Ticker", "AAPL", help="NSE: RELIANCE.NS, BSE: TCS.BO").strip().upper()
retrain = st.sidebar.button("Train / retrain model", type="primary")
refresh = st.sidebar.slider("Refresh every (seconds)", 30, 300, 60, 30)
st.sidebar.caption("Educational project, not financial advice.")

if not ticker:
    st.info("Enter a ticker symbol in the sidebar.")
    st.stop()


@st.cache_data(ttl=300)
def history(symbol):
    return m.get_history(symbol, "1y")


try:
    if retrain:
        with st.spinner(f"Training on {ticker}..."):
            m.train(ticker)
        st.success("Model trained and saved.")
    bundle = m.load(ticker)
except Exception as e:
    st.error(f"Could not train or load the model: {e}")
    st.stop()

if bundle is None:
    st.info(f"No saved model for {ticker}. Press **Train / retrain model** in the sidebar.")
    st.stop()


@st.fragment(run_every=refresh)
def live_panel():
    try:
        df = history(ticker)
        intraday = yf.Ticker(ticker).history(period="1d", interval="1m")
        if len(df) < 30:
            st.error("Not enough price data returned. Try again shortly.")
            return
        last = df["Close"].iloc[-1]
        change = bundle["model"].predict(m.make_features(df)[m.FEATURES].tail(1))[0]
        predicted = last * (1 + change)
    except Exception as e:
        st.error(f"Data fetch failed: {e}")
        return

    a, b, c = st.columns(3)
    if intraday.empty:
        a.metric("Latest price", "Unavailable")
    else:
        live = intraday["Close"].iloc[-1]
        a.metric("Latest price", f"{live:,.2f}", f"{live / last - 1:+.2%}")
    b.metric("Last completed close", f"{last:,.2f}")
    c.metric("Predicted next close", f"{predicted:,.2f}", f"{change:+.2%}")
    st.caption(f"Prediction is for the trading session after {df.index[-1]:%d %b %Y}. "
               "Yahoo data can be delayed.")

    if not intraday.empty:
        st.subheader("Latest session")
        data = intraday["Close"].reset_index(drop=True).reset_index()
        data.columns = ["Minute", "Price"]
        chart = alt.Chart(data).mark_line(point=True).encode(
            x="Minute:Q",
            y=alt.Y("Price:Q", scale=alt.Scale(zero=False)),
        )
        st.altair_chart(chart)


live_panel()

st.subheader("How good is the model?")
x, y, z = st.columns(3)
x.metric("Average error", f"{bundle['mae']:,.2f}")
y.metric("Error if 'no change'", f"{bundle['naive_mae']:,.2f}")
z.metric("Up/down accuracy", f"{bundle['direction']:.0%}")
if bundle["mae"] >= bundle["naive_mae"]:
    st.warning("This model does not beat simply assuming the price stays the same.")
test = bundle["test"].rename_axis("Date").reset_index()
test = test.melt("Date", var_name="Line", value_name="Price")
st.altair_chart(alt.Chart(test).mark_line().encode(
    x="Date:T",
    y=alt.Y("Price:Q", scale=alt.Scale(zero=False)),
    color="Line:N",
))
st.caption(f"Test period: final 20% of data. Model data up to {bundle['trained_to']}.")
