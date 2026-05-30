"""Training orchestration."""

import warnings

from tensorflow.keras.callbacks import EarlyStopping

from pipeline.evaluation import regression_metrics
from pipeline.features import prepare_sequence_data


warnings.filterwarnings("ignore")


def train_and_evaluate(data, predictor, epochs: int = 100, batch_size: int = 32):
    dataset = prepare_sequence_data(data)

    predictor.scaler = dataset["scaler"]
    predictor.build_lstm(
        input_shape=(dataset["x_train"].shape[1], dataset["x_train"].shape[2])
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )

    predictor.lstm_model.fit(
        dataset["x_train"],
        dataset["y_train"],
        validation_data=(dataset["x_val"], dataset["y_val"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=1,
    )

    train_prices = data["price"].iloc[: dataset["train_size"]]
    predictor.fit_arima(train_prices)

    validation_true = data["price"].iloc[
        dataset["train_size"] : dataset["test_start"]
    ].to_numpy()
    optimal_weights = predictor.optimize_weights(dataset["x_val"][-1], validation_true)
    print(
        "Optimal weights - "
        f"LSTM: {optimal_weights[0]:.2f}, ARIMA: {optimal_weights[1]:.2f}"
    )

    hybrid_pred, lstm_pred, arima_pred = predictor.predict_hybrid(dataset["x_test"][-1])
    actual = data["price"].iloc[dataset["test_start"] :].to_numpy()

    metrics = {
        "Hybrid": regression_metrics(actual, hybrid_pred),
        "LSTM": regression_metrics(actual, lstm_pred),
        "ARIMA": regression_metrics(actual, arima_pred),
    }
    return metrics, (hybrid_pred, lstm_pred, arima_pred), actual
