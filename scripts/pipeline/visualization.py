"""Plotting helpers."""

import matplotlib.pyplot as plt


def visualize_results(actual, predictions, title="Prediction Results"):
    plt.figure(figsize=(15, 6))
    plt.plot(actual[: len(predictions[0])], label="Actual", color="black")
    plt.plot(predictions[0], label="Hybrid", color="red")
    plt.plot(predictions[1], label="LSTM", color="blue")
    plt.plot(predictions[2], label="ARIMA", color="green")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()
