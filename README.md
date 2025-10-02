# DataSynthis_ML_JobTask — Stock Price Forecasting

End‑to‑end project that:
- Downloads stock data from Yahoo Finance
- Runs **EDA (8+ plots)**
- Trains and compares **ARIMA** and **LSTM** (Prophet optional if installed)
- Uses **rolling window evaluation** (RMSE, MAPE)
- Provides a **Streamlit app (`app.py`)**
- Ships with a **Jupyter Notebook** for full, documented workflow

> Python 3.11 is supported. GPU is optional for the PyTorch LSTM.

## Quickstart

```bash
# 1) Create & activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) Install deps
pip install -r requirements.txt

# 3) Run the notebook or the app
jupyter notebook  # open notebooks/StockForecasting.ipynb
streamlit run app.py
```

### Rolling Window Evaluation
We evaluate one-step-ahead forecasts across a sliding window and report **RMSE** and **MAPE**.

### Optional Prophet
`prophet` can be heavy to build; the notebook/app gracefully skips it if not available.

---
