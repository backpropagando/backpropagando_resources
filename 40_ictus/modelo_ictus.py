"""
@backpropagando · Reel 40 · A stroke classifier that looks great and isn't.

Builds a real model on the Kaggle Stroke Prediction Dataset:
  1. Load 5,110 patients.
  2. Clean: fill missing BMI with the median, one-hot encode the text columns.
  3. Stratified 80/20 train/test split.
  4. Train a Random Forest (no class balancing).
  5. Report accuracy... and how many strokes it actually catches.

Usage:
    uv sync
    uv run modelo_ictus.py                    # downloads the CSV from Kaggle into data/ on first run
    uv run modelo_ictus.py path/to/file.csv

Dataset: https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from datos import load_stroke

# Brand colours
ORANGE = "#FF5C23"
BLUE = "#C8F3FF"
DARK = "#0E1015"

TARGET = "stroke"
SEED = 42
PAUSE = 0.6  # seconds between steps, so the screen recording is easy to follow

# Clean, large log lines so they read well in a screen recording
logger.remove()
logger.add(sys.stdout, format="<level>{message}</level>", colorize=True)


def step(title: str) -> None:
    """Print a visible step header."""
    time.sleep(PAUSE)
    logger.info("")
    logger.info(f"── {title} ──")


def build_model(numeric: list[str], categorical: list[str]) -> Pipeline:
    """Imputation and encoding live inside the pipeline, so they are learnt on train only."""
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    forest = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    return Pipeline([("prep", prep), ("forest", forest)])


def plot_confusion(cm, out_path: Path) -> None:
    """Draw the confusion matrix in brand colours and save it."""
    labels = [["Sano → sano", "Sano → ictus"], ["Ictus → sano", "Ictus → ictus"]]
    fig, ax = plt.subplots(figsize=(6, 6), facecolor=DARK)
    ax.set_facecolor(DARK)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.invert_yaxis()
    ax.axis("off")
    for i in range(2):
        for j in range(2):
            # The missed strokes (row 1, col 0) are the cell that matters: highlight it
            highlight = (i, j) == (1, 0)
            ax.add_patch(plt.Rectangle((j + 0.04, i + 0.04), 0.92, 0.92,
                                       facecolor=ORANGE if highlight else "#1B1F27",
                                       edgecolor=BLUE, linewidth=1.5))
            ax.text(j + 0.5, i + 0.45, f"{cm[i, j]:,}".replace(",", "."),
                    ha="center", va="center", fontsize=26, fontweight="bold",
                    color=DARK if highlight else BLUE)
            ax.text(j + 0.5, i + 0.75, labels[i][j], ha="center", va="center",
                    fontsize=11, color=DARK if highlight else BLUE)
    ax.set_title("test · real → predicho", color=BLUE, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=DARK)
    logger.info(f"Confusion matrix saved to {out_path.name}")
    plt.show()


def main() -> None:
    here = Path(__file__).resolve().parent
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None

    step("1. Data")
    df = load_stroke(csv_path)
    y = df.pop(TARGET)
    logger.info(f"Patients: {len(df):,}")
    logger.info(f"Strokes:  {int(y.sum()):,}  ({y.mean():.2%})")

    step("2. Cleaning")
    categorical = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    numeric = [c for c in df.columns if c not in categorical]
    logger.info(f"Missing BMI: {int(df['bmi'].isna().sum())} → filled with the median")
    logger.info(f"Text columns → numbers (one-hot): {', '.join(categorical)}")

    step("3. Train / test split")
    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, stratify=y, random_state=SEED)
    logger.info(f"Train: {len(X_train):,} patients · Test: {len(X_test):,} patients")

    step("4. Training a Random Forest")
    model = build_model(numeric, categorical).fit(X_train, y_train)
    logger.info("Done")

    step("5. Results on test")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    caught, total = int(cm[1, 1]), int(cm[1].sum())

    time.sleep(PAUSE)
    logger.success(f"ACCURACY: {acc:.1%}")
    time.sleep(PAUSE * 2)
    logger.error(f"STROKES CAUGHT: {caught} of {total}   (recall {rec:.0%})")

    out_dir = here / "out"
    out_dir.mkdir(exist_ok=True)
    plot_confusion(cm, out_dir / "matriz_confusion.png")


if __name__ == "__main__":
    main()
