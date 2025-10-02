# src/rolling.py
import numpy as np
import pandas as pd
from .metrics import rmse, mape

def rolling_eval(series: pd.Series, fit_fn, predict_fn, window:int=252, horizon:int=1, step:int=1):
    """
    Generic rolling evaluation.
    - series: target time series (pd.Series or 1-D like)
    - fit_fn(train_series) -> model
    - predict_fn(model, last_obs, horizon) -> float/array of preds
    Returns (df, summary) where df has y_true/y_pred and summary has rmse/mape.
    """
    # ensure 1-D
    y = np.asarray(series, dtype=float).reshape(-1)
    dates = pd.to_datetime(series.index)

    preds = []
    trues = []
    pred_dates = []

    for start in range(0, len(y) - window - horizon + 1, step):
        end = start + window
        train = y[start:end].ravel()               # 1-D
        train_ser = pd.Series(train, index=dates[start:end])
        model = fit_fn(train_ser)

        pred = predict_fn(model, y[end - 1], horizon)
        pred = np.atleast_1d(pred).reshape(-1)[-1] # one-step
        true = y[end]

        preds.append(float(pred))
        trues.append(float(true))
        pred_dates.append(dates[end])

    df = pd.DataFrame({"y_true": trues, "y_pred": preds}, index=pd.to_datetime(pred_dates))
    summary = {"rmse": rmse(df["y_true"], df["y_pred"]), "mape": mape(df["y_true"], df["y_pred"])}
    return df, summary
