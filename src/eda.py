
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
import plotly.graph_objects as go

def plot_all(df: pd.DataFrame, outdir: str):
    # 1 price line
    ax = df["close"].plot(title="Close Price")
    fig = ax.get_figure(); fig.savefig(f"{outdir}/1_close.png"); plt.close(fig)
    # 2 volume
    ax = df["volume"].plot(title="Volume")
    fig = ax.get_figure(); fig.savefig(f"{outdir}/2_volume.png"); plt.close(fig)
    # 3 returns hist
    ax = df["return"].hist(bins=50); ax.set_title("Returns Histogram")
    fig = ax.get_figure(); fig.savefig(f"{outdir}/3_return_hist.png"); plt.close(fig)
    # 4 rolling mean
    ax = df["close"].rolling(30).mean().plot(title="30D Rolling Mean")
    fig = ax.get_figure(); fig.savefig(f"{outdir}/4_rollmean.png"); plt.close(fig)
    # 5 rolling volatility
    ax = df["return"].rolling(30).std().plot(title="30D Rolling Volatility")
    fig = ax.get_figure(); fig.savefig(f"{outdir}/5_rollvol.png"); plt.close(fig)
    # 6 ACF
    fig, ax = plt.subplots()
    plot_acf(df["close"].pct_change().dropna(), lags=40, ax=ax); ax.set_title("ACF of Returns")
    fig.savefig(f"{outdir}/6_acf.png"); plt.close(fig)
    # 7 PACF
    fig, ax = plt.subplots()
    plot_pacf(df["close"].pct_change().dropna(), lags=40, ax=ax, method="ywm")
    fig.savefig(f"{outdir}/7_pacf.png"); plt.close(fig)
    # 8 seasonal decomposition (additive on close)
    res = seasonal_decompose(df["close"], model="additive", period=252, extrapolate_trend="freq")
    fig = res.plot()
    fig.savefig(f"{outdir}/8_seasonal_decompose.png"); plt.close(fig)
    # 9 candlestick (bonus)
    fig = go.Figure(data=[go.Candlestick(x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"])])
    fig.update_layout(title="Candlestick") 
    fig.write_html(f"{outdir}/9_candlestick.html")
