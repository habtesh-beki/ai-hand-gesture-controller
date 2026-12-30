"""Train and evaluate the Random Forest.   python -m src.ml.train

Folds are split by recording, so frames of one recording never appear in both
training and test data.
"""
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import StratifiedGroupKFold

from ..config import ROOT
from . import dataset


def new_model():
    return RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                  class_weight="balanced", random_state=0, n_jobs=-1)


def train(raw_dir, model_path, report_dir):
    X, y, groups = dataset.load(Path(raw_dir))
    if len(y) == 0:
        raise ValueError("no samples; run: python -m src.ml.collect")
    per_class = {c: len(set(groups[y == c])) for c in np.unique(y)}
    if len(per_class) < 2 or min(per_class.values()) < 2:
        raise ValueError("need 2+ gestures with 2+ separate recordings each, got "
                         f"recordings per gesture: {per_class}")
    folds = StratifiedGroupKFold(n_splits=min(5, min(per_class.values())),
                                 shuffle=True, random_state=0)
    predicted = np.empty_like(y)
    for train_idx, test_idx in folds.split(X, y, groups):
        predicted[test_idx] = new_model().fit(X[train_idx], y[train_idx]).predict(X[test_idx])

    report = classification_report(y, predicted, zero_division=0)
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "classification_report.txt").write_text(report)
    ConfusionMatrixDisplay.from_predictions(y, predicted, xticks_rotation=45)
    plt.tight_layout()
    plt.savefig(report_dir / "confusion_matrix.png", dpi=140)
    plt.close("all")

    model = new_model().fit(X, y)
    model.n_jobs = 1  # threading overhead dominates single-sample prediction
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": X.shape[1]}, model_path)
    return report


def main():
    try:
        report = train(ROOT / "data" / "raw", ROOT / "models" / "gesture_rf.joblib",
                       ROOT / "data" / "processed")
    except ValueError as exc:
        sys.exit(str(exc))
    print(report)
    print("model: models/gesture_rf.joblib | plots: data/processed/\n"
          "enable with 'classifier: ml' in config/config.yaml")


if __name__ == "__main__":
    main()
