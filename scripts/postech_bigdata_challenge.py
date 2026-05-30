"""Main entrypoint for the POSTECH BigData Challenge price predictor."""

from pathlib import Path

from pipeline.data_loader import load_market_data
from pipeline.features import build_model_dataframe
from pipeline.models.hybrid import HybridPricePredictor
from pipeline.training import train_and_evaluate
from pipeline.visualization import visualize_results


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    merged_data = load_market_data(DATA_DIR)
    model_data = build_model_dataframe(merged_data)

    predictor = HybridPricePredictor(forecast_horizon=24)
    metrics, predictions, actual = train_and_evaluate(model_data, predictor)

    print("Model Performance")
    for model_name, model_metrics in metrics.items():
        print(f"\n{model_name}")
        for metric_name, value in model_metrics.items():
            print(f"{metric_name}: {value:.4f}")

    visualize_results(actual, predictions)


if __name__ == "__main__":
    main()
