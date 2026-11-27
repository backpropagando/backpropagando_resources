import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from dataset import load_stroke

# Brand colours
ORANGE = "#FF5C23"
BLUE = "#C8F3FF"
DARK = "#0E1015"

TARGET = "stroke"
SEED = 42
TARGET_RECALL = 0.80  # we want to catch at least 8 in 10 strokes
PAUSE = 0.6  # seconds between steps, so the screen recording is easy to follow

# Clean, large log lines so they read well in a screen recording
logger.remove()
logger.add(sys.stdout, format="<level>{message}</level>", colorize=True)


def step(title: str) -> None:
    """Print a visible step header."""
    time.sleep(PAUSE)
    logger.info("")
    logger.info(f"── {title} ──")


def build_model(numeric: list[str], categorical: list[str], balanced: bool) -> Pipeline:
    """Same Random Forest as in reel 40; optionally with class weights."""
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    forest = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1,
                                    class_weight="balanced" if balanced else None)
    return Pipeline([("prep", prep), ("forest", forest)])


def pick_threshold(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    """Highest threshold that reaches TARGET_RECALL on out-of-fold train predictions (the test set is never seen)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    for threshold in np.sort(np.unique(proba))[::-1]:
        if ((proba >= threshold) & (y == 1)).sum() / y.sum() >= TARGET_RECALL:
            return float(threshold)
    return 0.0


def report(y_true: pd.Series, y_pred: np.ndarray, show_accuracy: bool = False) -> np.ndarray:
    """Log how many strokes are caught (and, if asked, accuracy and false alarms)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    caught, total, false_alarms = int(cm[1, 1]), int(cm[1].sum()), int(cm[0, 1])
    time.sleep(PAUSE)
    if show_accuracy:
        logger.warning(f"ACCURACY: {accuracy_score(y_true, y_pred):.1%}")
        time.sleep(PAUSE)
    log = logger.success if caught / total >= TARGET_RECALL - 0.05 else logger.error
    log(f"STROKES CAUGHT: {caught} of {total}   (recall {caught / total:.0%})")
    if show_accuracy:
        time.sleep(PAUSE)
        logger.warning(f"FALSE ALARMS: {false_alarms} of {int(cm[0].sum())} healthy patients")
    return cm


def plot_confusion(cm, out_path: Path) -> None:
    """Draw the confusion matrix in brand colours and save it."""
    labels = [["Healthy → healthy", "Healthy → stroke"], ["Stroke → healthy", "Stroke → stroke"]]
    fig, ax = plt.subplots(figsize=(6, 6), facecolor=DARK)
    ax.set_facecolor(DARK)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.invert_yaxis()
    ax.axis("off")
    for i in range(2):
        for j in range(2):
            # Now the caught strokes (row 1, col 1) are the cell that matters: highlight it
            highlight = (i, j) == (1, 1)
            ax.add_patch(plt.Rectangle((j + 0.04, i + 0.04), 0.92, 0.92,
                                       facecolor=ORANGE if highlight else "#1B1F27",
                                       edgecolor=BLUE, linewidth=1.5))
            ax.text(j + 0.5, i + 0.45, f"{cm[i, j]:,}",
                    ha="center", va="center", fontsize=26, fontweight="bold",
                    color=DARK if highlight else BLUE)
            ax.text(j + 0.5, i + 0.75, labels[i][j], ha="center", va="center",
                    fontsize=11, color=DARK if highlight else BLUE)
    ax.set_title("test · actual → predicted", color=BLUE, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=DARK)
    logger.info(f"Confusion matrix saved to {out_path.name}")
    plt.show()


def main() -> None:
    here = Path(__file__).resolve().parent
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None

    # Same data, cleaning and split as reel 40, so the comparison is fair
    df = load_stroke(csv_path)
    y = df.pop(TARGET)
    categorical = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    numeric = [c for c in df.columns if c not in categorical]
    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, stratify=y, random_state=SEED)

    step("0. Before (reel 40)")
    baseline = build_model(numeric, categorical, balanced=False).fit(X_train, y_train)
    report(y_test, baseline.predict(X_test))

    step("1. Fix: class weights")
    weighted = build_model(numeric, categorical, balanced=True).fit(X_train, y_train)
    report(y_test, weighted.predict(X_test))

    step("2. Fix: decision threshold")
    threshold = pick_threshold(build_model(numeric, categorical, balanced=True), X_train, y_train)
    logger.info(f"Threshold: 50% → {threshold:.0%}  (chosen on train, test unseen)")

    step("3. Results on test")
    y_pred = (weighted.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    cm = report(y_test, y_pred, show_accuracy=True)

    out_dir = here / "out"
    out_dir.mkdir(exist_ok=True)
    plot_confusion(cm, out_dir / "confusion_matrix_fixed.png")


if __name__ == "__main__":
    main()
