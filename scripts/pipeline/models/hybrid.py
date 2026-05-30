"""Hybrid LSTM and ARIMA predictor."""

import numpy as np
from sklearn.metrics import mean_squared_error

from pipeline.models.arima import fit_sarimax
from pipeline.models.lstm import build_lstm_model


class HybridPricePredictor:
    def __init__(self, forecast_horizon: int = 24, lstm_weight=0.7, arima_weight=0.3):
        self.forecast_horizon = forecast_horizon
        self.lstm_weight = lstm_weight
        self.arima_weight = arima_weight
        self.lstm_model = None
        self.arima_model = None
        self.scaler = None

    def build_lstm(self, input_shape):
        self.lstm_model = build_lstm_model(input_shape)
        return self.lstm_model

    def fit_arima(self, price_data):
        self.arima_model = fit_sarimax(price_data)
        return self.arima_model

    def predict_lstm(self, sequence):
        predictions = []
        current_sequence = sequence.copy()

        for _ in range(self.forecast_horizon):
            next_prediction = self.lstm_model.predict(
                current_sequence.reshape(1, *current_sequence.shape),
                verbose=0,
            )
            predictions.append(next_prediction[0, 0])

            current_sequence = np.roll(current_sequence, -1, axis=0)
            current_sequence[-1, 0] = next_prediction[0, 0]

        return np.array(predictions).reshape(-1, 1)

    def inverse_scale_target(self, scaled_target, feature_count):
        padded = np.concatenate(
            [scaled_target, np.zeros((len(scaled_target), feature_count - 1))],
            axis=1,
        )
        return self.scaler.inverse_transform(padded)[:, 0]

    def predict_hybrid(self, sequence):
        scaled_lstm_pred = self.predict_lstm(sequence)
        lstm_pred = self.inverse_scale_target(scaled_lstm_pred, sequence.shape[1])
        arima_pred = np.asarray(self.arima_model.forecast(self.forecast_horizon))
        hybrid_pred = self.lstm_weight * lstm_pred + self.arima_weight * arima_pred
        return hybrid_pred, lstm_pred, arima_pred

    def optimize_weights(self, validation_sequence, validation_true):
        best_mse = float("inf")
        best_weights = (self.lstm_weight, self.arima_weight)

        for lstm_weight in np.arange(0.5, 1.0, 0.1):
            self.lstm_weight = float(lstm_weight)
            self.arima_weight = float(1 - lstm_weight)

            prediction, _, _ = self.predict_hybrid(validation_sequence)
            mse = mean_squared_error(
                validation_true[: self.forecast_horizon],
                prediction[: self.forecast_horizon],
            )

            if mse < best_mse:
                best_mse = mse
                best_weights = (self.lstm_weight, self.arima_weight)

        self.lstm_weight, self.arima_weight = best_weights
        return best_weights
