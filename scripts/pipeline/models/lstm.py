"""LSTM model factory."""

from tensorflow.keras.layers import LSTM, BatchNormalization, Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


def build_lstm_model(input_shape):
    model = Sequential(
        [
            LSTM(128, return_sequences=True, input_shape=input_shape, activation="tanh"),
            Dropout(0.2),
            BatchNormalization(),
            LSTM(64, return_sequences=True, activation="tanh"),
            Dropout(0.2),
            BatchNormalization(),
            LSTM(32, activation="tanh"),
            Dropout(0.2),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    return model
