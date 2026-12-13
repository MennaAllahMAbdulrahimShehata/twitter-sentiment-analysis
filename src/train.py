"""Compare text classifiers, keep the best one, and report test metrics.

Run from the project root:  python -m src.train
"""
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .data import load_clean

SEED = 42
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def candidates() -> dict:
    return {
        "Logistic Regression": LogisticRegression(C=5, class_weight="balanced", max_iter=2000),
        "Linear SVM": LinearSVC(class_weight="balanced"),
        "Complement Naive Bayes": ComplementNB(),
    }


def pipeline(model):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), model)


def split():
    df = load_clean()
    return train_test_split(df["text"], df["label"], test_size=0.2,
                            stratify=df["label"], random_state=SEED)


def train() -> tuple:
    X_train, X_test, y_train, y_test = split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # F1 of the abusive class: accuracy is misleading when that class is rare.
    cv_f1 = {
        name: float(cross_val_score(pipeline(m), X_train, y_train, cv=cv, scoring="f1").mean())
        for name, m in candidates().items()
    }
    best = max(cv_f1, key=cv_f1.get)
    model = pipeline(candidates()[best]).fit(X_train, y_train)
    pred = model.predict(X_test)
    report = {
        "best_model": best,
        "cv_f1": cv_f1,
        "test": {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
        },
        "baseline_accuracy": float((y_test == 0).mean()),
        "test_size": len(y_test),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }
    return model, report


def main() -> None:
    model, report = train()
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
