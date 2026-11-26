"""Shared data loader for Reel 40: downloads the Kaggle stroke dataset on first run."""

import shutil
import sys
from pathlib import Path

import pandas as pd
from loguru import logger

DATASET = "fedesoriano/stroke-prediction-dataset"
CSV_NAME = "healthcare-dataset-stroke-data.csv"
DATA_DIR = Path(__file__).resolve().parent / "data"


def ensure_csv(csv_path: Path | None = None) -> Path:
    """Return the CSV path, downloading it from Kaggle into data/ if it is not there yet."""
    target = csv_path or DATA_DIR / CSV_NAME
    if target.exists():
        return target
    logger.info(f"{target.name} not found: downloading {DATASET} from Kaggle…")
    try:
        import kagglehub

        cache = Path(kagglehub.dataset_download(DATASET))
    except Exception as exc:  # network, credentials, etc.
        logger.error(f"Download failed ({exc}). Get the CSV from "
                     f"https://www.kaggle.com/datasets/{DATASET} and put it in {DATA_DIR}")
        sys.exit(1)
    found = next(cache.rglob(CSV_NAME), None)
    if found is None:
        logger.error(f"{CSV_NAME} not found inside {cache}")
        sys.exit(1)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(found, target)
    logger.info(f"Saved to {target}")
    return target


def load_stroke(csv_path: Path | None = None) -> pd.DataFrame:
    """Load the dataset (the original CSV writes missing BMI as "N/A"), without the id column."""
    path = ensure_csv(csv_path)
    return pd.read_csv(path, na_values=["N/A"]).drop(columns="id", errors="ignore")
