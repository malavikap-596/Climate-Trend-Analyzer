# src/forecasting.py
from statsmodels.tsa.arima.model import ARIMA

def forecast_temperature(series, steps=24):
    """
    Forecast future temperature using ARIMA
    """
    model = ARIMA(series, order=(1,1,1))
    model_fit = model.fit()

    forecast = model_fit.forecast(steps=steps)
    return forecast