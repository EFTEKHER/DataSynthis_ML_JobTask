
import pandas as pd

def is_prophet_available():
    try:
        from prophet import Prophet  # type: ignore
        return True
    except Exception:
        return False

def fit_prophet(train: pd.Series):
    from prophet import Prophet
    df = pd.DataFrame({"ds": train.index.tz_localize(None), "y": train.values})
    m = Prophet(daily_seasonality=True, weekly_seasonality=False, yearly_seasonality=False)
    m.fit(df)
    return m

def predict_prophet(model, last_obs, horizon=1, start_date=None):
    import pandas as pd
    future = pd.DataFrame({"ds": pd.date_range(start=model.history["ds"].iloc[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")})
    fc = model.predict(future)
    return fc["yhat"].values
