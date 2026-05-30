# POSTECH BigData Challenge

This repository contains Python script versions of the original Jupyter notebooks for the POSTECH BigData Challenge work.

## Structure

- `scripts/postech_bigdata_challenge.py`: main training entrypoint.
- `scripts/pipeline/data_loader.py`: CSV loading and timestamp-based merging.
- `scripts/pipeline/features.py`: feature selection and sequence dataset preparation.
- `scripts/pipeline/models/lstm.py`: LSTM model definition.
- `scripts/pipeline/models/arima.py`: SARIMAX/ARIMA model fitting.
- `scripts/pipeline/models/hybrid.py`: hybrid LSTM + ARIMA prediction logic.
- `scripts/pipeline/training.py`: training, weight optimization, and evaluation flow.
- `scripts/pipeline/evaluation.py`: regression metrics.
- `scripts/pipeline/visualization.py`: prediction plots.
- `scripts/untitled*.py`: additional experiment scripts converted from notebooks.
- `data/`: local CSV data files used by the scripts. These are intentionally ignored by Git.
- `*.keras`, `*.h5`: local model artifacts, also ignored by Git.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python scripts/postech_bigdata_challenge.py
```

The converted scripts resolve data paths relative to this project directory, so the CSV files should stay under `data/`.
