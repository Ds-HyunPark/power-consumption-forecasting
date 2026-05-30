"""Data loading and merging helpers."""

from pathlib import Path

import pandas as pd


REAL_TIME_PRICE_FILE = "제주전력시장_시장전기가격_실시간가격.csv"
DAY_AHEAD_PRICE_FILE = "제주전력시장_시장전기가격_하루전가격.csv"
MARKET_STATUS_FILE = "제주전력시장_현황데이터.csv"


def _read_csv(data_dir: Path, filename: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / filename)


def _add_kst_timestamp(df: pd.DataFrame, source_column: str = "ts") -> pd.DataFrame:
    result = df.copy()
    result["timestamp"] = pd.to_datetime(result[source_column], unit="s")
    result["timestamp"] = (
        result["timestamp"].dt.tz_localize("UTC").dt.tz_convert("Asia/Seoul")
    )
    return result


def load_market_data(data_dir: Path) -> pd.DataFrame:
    """Load raw CSV files and merge them by timestamp."""
    real_time_price = _add_kst_timestamp(_read_csv(data_dir, REAL_TIME_PRICE_FILE))
    day_ahead_price = _add_kst_timestamp(_read_csv(data_dir, DAY_AHEAD_PRICE_FILE))
    market_status = _add_kst_timestamp(_read_csv(data_dir, MARKET_STATUS_FILE))

    merged = pd.merge(real_time_price, day_ahead_price, on="timestamp", how="inner")
    return pd.merge(merged, market_status, on="timestamp", how="inner")
