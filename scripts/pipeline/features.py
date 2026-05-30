"""Feature selection and sequence dataset preparation."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


RAW_TO_MODEL_COLUMNS = {
    "실시간 임시 가격(원/kWh)": "price",
    "공급능력(kW)": "supply",
    "현재 수요(kW)": "demand",
    "태양광 발전량kW)": "solar",
    "풍력 발전량(kW)": "wind",
    "신재생 발전량 총합(kW)": "renewable",
}


def build_model_dataframe(merged_data: pd.DataFrame) -> pd.DataFrame:
    """Select model columns, rename them, and remove missing rows."""
    data = merged_data[list(RAW_TO_MODEL_COLUMNS.keys())].rename(
        columns=RAW_TO_MODEL_COLUMNS
    )
    data = data.dropna()
    data.index = pd.to_datetime(merged_data.loc[data.index, "timestamp"])
    return data


def prepare_sequence_data(
    data: pd.DataFrame,
    sequence_length: int = 24,
    test_size: float = 0.2,
    val_size: float = 0.1,
):
    """Scale tabular time-series data and split it chronologically."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    sequences = []
    targets = []
    for i in range(len(scaled_data) - sequence_length):
        sequences.append(scaled_data[i : i + sequence_length])
        targets.append(scaled_data[i + sequence_length, 0])

    x = np.array(sequences)
    y = np.array(targets).reshape(-1, 1)

    train_size = int(len(x) * (1 - test_size - val_size))
    validation_size = int(len(x) * val_size)
    test_start = train_size + validation_size

    return {
        "x_train": x[:train_size],
        "y_train": y[:train_size],
        "x_val": x[train_size:test_start],
        "y_val": y[train_size:test_start],
        "x_test": x[test_start:],
        "y_test": y[test_start:],
        "scaler": scaler,
        "train_size": train_size,
        "validation_size": validation_size,
        "test_start": test_start,
    }
