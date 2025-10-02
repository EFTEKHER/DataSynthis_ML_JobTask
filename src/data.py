import numpy as np
import pandas as pd
import yfinance as yf

def load_yahoo(ticker: str, start: str = "2015-01-01", end: str | None = None) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    df = df.rename(columns={
        "Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"
    }).dropna().copy()

    # simple returns
    df["return"] = df["close"].pct_change()

    # log-returns (robust): log(1 + r)
    df["log_return"] = np.log1p(df["return"])

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    return df.dropna()
