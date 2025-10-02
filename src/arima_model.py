
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

def fit_arima(train: pd.Series, order=(5,1,0)):
    model = SARIMAX(train, order=order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    return res

def predict_arima(model, last_obs, horizon=1):
    fc = model.get_forecast(steps=horizon)
    return fc.predicted_mean.values
