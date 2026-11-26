"""
Demo for @backpropagando · Reel 40 «Mi modelo acierta el 95 % y no vale para nada».

A "model" that always answers "no stroke" on the Kaggle Stroke Prediction Dataset
(5,110 patients). Accuracy looks great; it does not catch a single stroke.

Usage:
    uv sync
    uv run demo_ictus.py                     # downloads the CSV from Kaggle into data/ on first run
    uv run demo_ictus.py path/to/file.csv

Dataset: https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from loguru import logger
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score

from datos import load_stroke

# Brand colours
ORANGE = "#FF5C23"
BLUE = "#C8F3FF"
DARK = "#0E1015"

TARGET = "stroke"

# Clean, large log lines so they read well in a screen recording
logger.remove()
logger.add(sys.stdout, format="<level>{message}</level>", colorize=True)


def load_data(csv_path: Path | None) -> tuple[pd.DataFrame, pd.Series]:
    """Load the dataset and split it into features and labels."""
    df = load_stroke(csv_path)
    return df.drop(columns=TARGET), df[TARGET]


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
    ax.set_title("real → predicho", color=BLUE, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=DARK)
    logger.info(f"Confusion matrix saved to {out_path}")
    plt.show()


def main() -> None:
    here = Path(__file__).resolve().parent
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None

    X, y = load_data(csv_path)
    n_total, n_pos = len(y), int(y.sum())
    logger.info(f"Patients: {n_total:,}")
    logger.info(f"Strokes:  {n_pos:,}  ({n_pos / n_total:.2%})")

    # The "model": always predicts the majority class (no stroke)
    model = DummyClassifier(strategy="most_frequent").fit(X, y)
    y_pred = model.predict(X)

    acc = accuracy_score(y, y_pred)
    rec = recall_score(y, y_pred, zero_division=0)
    cm = confusion_matrix(y, y_pred, labels=[0, 1])
    caught = int(cm[1, 1])

    logger.success(f"ACCURACY: {acc:.2%}")
    logger.error(f"RECALL:   {rec:.0%}   (strokes caught: {caught} of {n_pos})")

    out_dir = here / "out"
    out_dir.mkdir(exist_ok=True)
    plot_confusion(cm, out_dir / "matriz_confusion.png")


if __name__ == "__main__":
    main()
