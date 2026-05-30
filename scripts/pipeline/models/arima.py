"""ARIMA/SARIMAX model helpers."""

from statsmodels.tsa.statespace.sarimax import SARIMAX


def fit_sarimax(price_data):
    return SARIMAX(
        price_data,
        order=(2, 1, 2),
        seasonal_order=(1, 1, 1, 24),
        enforce_stationarity=False,
    ).fit(disp=False)
