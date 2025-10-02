# app.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------- allow importing from src/ ----------
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:  # add project root
    sys.path.append(str(ROOT))

from src.data import load_yahoo
from src.arima_model import fit_arima, predict_arima
from src.lstm_model import fit_lstm, predict_lstm
from src.prophet_model import is_prophet_available, fit_prophet, predict_prophet
from src.rolling import rolling_eval

# -----------------------------#
#   PAGE & THEME + TAILWIND
# -----------------------------#
st.set_page_config(page_title="Stock Forecasting — DataSynthis", layout="wide")

st.markdown(
    """
    <link href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css" rel="stylesheet">
    <style>
      .stApp { background: #f8fafc; }
      .ds-card { background:#ffffff; border-radius:1rem; box-shadow:0 8px 24px rgba(0,0,0,.06); padding:1.25rem; }
      .ds-title { font-weight:800; color:#1d4ed8; }
      .ds-h2 { font-size:1.125rem; font-weight:700; color:#0f172a; margin-bottom:.25rem;}
      .ds-sub { color:#475569; margin:.25rem 0 .75rem;}
      .ds-kpi { font-size:1.5rem; font-weight:700; color:#0f172a;}
      .ds-spacer { height: 0.75rem; }
      .block-container { padding-top: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------#
#   HEADER
# -----------------------------#
st.markdown(
    """
    <div class="w-full flex flex-col items-center text-center mb-2">
        <h1 class="text-3xl md:text-4xl ds-title">📈 Stock Forecasting</h1>
        <p class="text-gray-600 mt-1">ARIMA vs LSTM <span class="ds-pill">Prophet optional</span></p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------#
#   SIDEBAR
# -----------------------------#
with st.sidebar:
    st.markdown('<div class="ds-card">', unsafe_allow_html=True)
    st.markdown('<div class="ds-h2">⚙️ Controls</div>', unsafe_allow_html=True)

    ticker = st.text_input("Ticker", value="AAPL")
    col_dates = st.columns(2)
    with col_dates[0]:
        start = st.date_input("Start", value=pd.to_datetime("2018-01-01"))
    with col_dates[1]:
        end = st.date_input("End", value=pd.Timestamp.today())

    st.markdown('<div class="ds-sub">Rolling evaluation</div>', unsafe_allow_html=True)
    window = st.number_input("Window (days)", min_value=100, max_value=1000, value=252, step=5)
    step = st.number_input("Step size", min_value=1, max_value=30, value=5, step=1)

    st.markdown('<div class="ds-sub">LSTM options</div>', unsafe_allow_html=True)
    lookback = st.number_input("Lookback", min_value=20, max_value=180, value=60, step=5)
    epochs = st.number_input("Epochs", min_value=10, max_value=300, value=80, step=10)

    run_btn = st.button("▶ Run evaluation")
    st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------#
#   LOAD DATA
# -----------------------------#
st.markdown('<div class="ds-card">', unsafe_allow_html=True)
st.markdown('<div class="ds-h2">Data</div><div class="ds-sub">Yahoo Finance (close price)</div>', unsafe_allow_html=True)

with st.spinner(f"Downloading {ticker} ..."):
    df = load_yahoo(ticker, start=str(start), end=str(end))

if df.empty:
    st.warning("No data returned. Try different date range/ticker.")
    st.stop()

st.line_chart(df["close"])
st.markdown('</div>', unsafe_allow_html=True)

series = df["close"].astype(float)

# Give freq to fix ARIMA warnings
try:
    freq = pd.infer_freq(series.index)
    series.index = series.index.asfreq(freq or "B")
except Exception:
    pass

# -----------------------------#
#   RUN EVALS
# -----------------------------#
if run_btn:
    # --- ARIMA ---
    with st.spinner("Running ARIMA..."):
        def arima_fit_fn(train): return fit_arima(train, order=(5, 1, 0))
        def arima_pred_fn(model, last_obs, horizon): return predict_arima(model, last_obs, horizon)
        arima_df, arima_summary = rolling_eval(series, arima_fit_fn, arima_pred_fn, window=int(window), horizon=1, step=int(step))

    # --- LSTM ---
    with st.spinner("Running LSTM..."):
        def lstm_fit_fn(train):
            return fit_lstm(train, lookback=int(lookback), epochs=int(epochs),
                            batch_size=64, lr=1e-3, patience=12)
        def lstm_pred_fn(state, last_obs, horizon): return predict_lstm(state, last_obs, horizon)
        lstm_df, lstm_summary = rolling_eval(series, lstm_fit_fn, lstm_pred_fn, window=int(window), horizon=1, step=int(step))

    # --- Prophet (optional) ---
    pro_df, pro_summary = None, None
    if is_prophet_available():
        with st.spinner("Running Prophet..."):
            def pr_fit_fn(train): return fit_prophet(train)
            def pr_pred_fn(model, last_obs, horizon): return predict_prophet(model, last_obs, horizon)
            pro_df, pro_summary = rolling_eval(series, pr_fit_fn, pr_pred_fn, window=int(window), horizon=1, step=int(step))

    # --- Combine perf table ---
    rows = [("ARIMA", arima_summary["rmse"], arima_summary["mape"]),
            ("LSTM",  lstm_summary["rmse"],  lstm_summary["mape"])]
    if pro_summary:
        rows.append(("Prophet", pro_summary["rmse"], pro_summary["mape"]))
    perf = pd.DataFrame(rows, columns=["Model", "RMSE", "MAPE (%)"]).sort_values("RMSE")

    st.dataframe(perf.style.highlight_min(axis=0, color="#d1fae5"), width="stretch")

    # -----------------------------#
    #   FIXED PLOT ALIGNMENT
    # -----------------------------#
    st.markdown('<div class="ds-card">', unsafe_allow_html=True)
    st.markdown('<div class="ds-h2">Predictions vs Truth (last 300 points)</div>', unsafe_allow_html=True)

    truth = pd.Series(np.ravel(series), index=series.index, name="Truth")
    truth = truth.sort_index()
    truth_tail = truth.iloc[-300:]
    truth_idx = truth_tail.index

    def _align_to_truth(pred, truth_index):
        s = pd.Series(np.ravel(pred))
        if isinstance(pred, pd.Series):
            s.index = pred.index
        if not isinstance(s.index, pd.DatetimeIndex):
            s.index = truth_index[-len(s):]
        else:
            s = s.sort_index()
            s = s.reindex(truth_index, method="nearest")
            s.index = truth_index
        return s.reindex(truth_index)

    arima_line = _align_to_truth(arima_df["y_pred"], truth_idx).rename("ARIMA pred")
    lstm_line  = _align_to_truth(lstm_df["y_pred"],  truth_idx).rename("LSTM pred")
    pieces = [truth_tail, arima_line, lstm_line]
    if pro_df is not None:
        prophet_line = _align_to_truth(pro_df["y_pred"], truth_idx).rename("Prophet pred")
        pieces.append(prophet_line)

    plot_df = pd.concat(pieces, axis=1)
    st.line_chart(plot_df, width="stretch")
    st.markdown('</div>', unsafe_allow_html=True)

#   FOOTER (with your CV links)
# -----------------------------#
st.markdown(
    """
    <div class="w-full ds-card ds-footer mt-6">
      <div class="grid md:grid-cols-4 gap-6">
        <div>
          <h4>👤 Eftekher Ali Efte</h4>
          <ul>
            <li><a href="mailto:eftekherali2000@gmail.com">eftekherali2000@gmail.com</a></li>
            <li><a href="tel:+8801829329907">+880-1829329907</a></li>
          </ul>
        </div>
        <div>
          <h4>🔗 Profiles</h4>
          <ul>
            <li><a href="https://www.linkedin.com/in/eftekher-ali-efte-589a82299/" target="_blank">LinkedIn</a></li>
            <li><a href="https://github.com/EFTEKHER" target="_blank">GitHub</a></li>
            <li><a href="https://eftekheraliefteweb.vercel.app/" target="_blank">Portfolio</a></li>
            <li><a href="https://codeforces.com/profile/dont_love_anyone" target="_blank">Codeforces</a></li>
          </ul>
        </div>
        <div>
          <h4>🧪 Projects & Orgs</h4>
          <ul>
            <li><a href="https://inteacc.com/" target="_blank">Inteacc Softech Solutions</a></li>
            <li><a href="https://www.legalempowermentbd.org/" target="_blank">Legal Empowerment Bangladesh</a></li>
            <li><a href="https://binary2ai.vercel.app/" target="_blank">Binary2AI</a></li>
            <li><a href="https://bloggyefte.vercel.app/login" target="_blank">Ecommerce & Blog (MERN)</a></li>
            <li><a href="https://diabetes-fortendxxx.vercel.app/login" target="_blank">Diabetes Diet Recommender</a></li>
            <li><a href="https://networkintrusiondetectionbyrana.vercel.app/login" target="_blank">Network Intrusion Detection</a></li>
          </ul>
        </div>
        <div>
          <h4>📚 Extras</h4>
          <ul>
            <li><a href="https://www.linkedin.com/posts/eftekher-ali-efte-589a82299_react-cnn-bd-activity-7316166115934507008-TSCT" target="_blank">Plant Disease CNN (post)</a></li>
            <li><a href="https://oinventory.vercel.app/" target="_blank">Office Management System</a></li>
            <li><a href="https://orbitdakshinkhan.vercel.app/" target="_blank">Orbit Coaching Center</a></li>
            <li><a href="https://www.cse.ruet.ac.bd/almehedihasan" target="_blank">Ref: Dr. Al Mehedi Hasan</a></li>
          </ul>
        </div>
      </div>
      <div class="text-center text-xs text-gray-500 mt-4">
        Built for <span class="font-semibold">DataSynthis_ML_JobTask</span> · Streamlit + Tailwind CSS
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)