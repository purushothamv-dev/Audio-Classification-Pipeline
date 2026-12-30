"""Compare classifiers, train the best and save artifacts."""
    
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import LABELS, Config
from .dataset import build_dataset


def build_candidates(cfg: Config) -> dict:
    return {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "svm_rbf": make_pipeline(StandardScaler(), CalibratedClassifierCV(
            SVC(kernel="rbf", C=3.0), cv=3)),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=cfg.random_state, n_jobs=-1),
    }


def train_and_save(data_dir, cfg: Config) -> dict:
    X, y, files = build_dataset(data_dir, cfg)
    X_train, X_test, y_train, y_test, _, f_test = train_test_split(
        X, y, files, test_size=cfg.test_size, stratify=y, random_state=cfg.random_state
    )
    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)

    candidates = {}
    best_name, best_score, best_model = None, -1.0, None
    for name, model in build_candidates(cfg).items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        candidates[name] = {"cv_macro_f1_mean": round(float(scores.mean()), 4),
                            "cv_macro_f1_std": round(float(scores.std()), 4)}
        if scores.mean() > best_score:
            best_name, best_score, best_model = name, float(scores.mean()), model

    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    labels = list(LABELS)
    report = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)
    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "per_class_f1": {lab: round(float(report[lab]["f1-score"]), 4) for lab in labels},
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
    }

    out = Path(cfg.artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"name": best_name, "model": best_model}, out / "model.joblib")

    fig_ax = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=labels, cmap="Blues", colorbar=False)
    fig_ax.ax_.set_title("Confusion matrix (test set)")
    fig_ax.figure_.tight_layout()
    fig_ax.figure_.savefig(out / "confusion_matrix.png", dpi=120)

    wrong = np.asarray(y_pred) != np.asarray(y_test)
    with open(out / "errors.csv", "w") as fh:
        fh.write("file,true_label,predicted_label\n")
        for f, t, p in zip(np.asarray(f_test)[wrong], np.asarray(y_test)[wrong], np.asarray(y_pred)[wrong]):
            fh.write(f"{f},{t},{p}\n")

    summary = {
        "best_model": best_name,
        "candidates": candidates,
        "test": test_metrics,
        "train_clips": int(len(X_train)),
        "test_clips": int(len(X_test)),
        "feature_count": int(X.shape[1]),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary
