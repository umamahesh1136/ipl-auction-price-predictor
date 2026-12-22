"""Train the pipeline, evaluate it on unseen data and save it for the Streamlit app.

    python src/train.py
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.preprocessing import (BEST_PARAMS, METRICS_PATH, MODEL_PATH, SELECTED_FEATURES, TARGET,
                               build_pipeline, compute_role_means, load_clean_data)


def build_schema(X_train: pd.DataFrame) -> dict:
    """Describe the input fields of the app: a number box (with a default) or a drop-down (with options)."""
    schema = {}
    for col in X_train.columns:
        s = X_train[col].dropna()
        if pd.api.types.is_numeric_dtype(s):
            cast = int if pd.api.types.is_integer_dtype(s) else float
            schema[col] = {"kind": "number", "default": cast(s.median())}
        else:
            schema[col] = {"kind": "choice", "options": sorted(s.astype(str).unique().tolist())}
    return schema


def fit_pipeline():
    """Load the data, split it and train the pipeline."""
    df = load_clean_data()
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = build_pipeline(compute_role_means(X_train))
    pipe.fit(X_train, y_train)
    return pipe, X_train, X_test, y_train, y_test


def build_bundle() -> dict:
    """Train a fresh model and return it WITHOUT writing files (the app uses this as a fallback)."""
    pipe, X_train, *_ = fit_pipeline()
    return {"pipeline": pipe, "schema": build_schema(X_train)}


def main():
    pipe, X_train, X_test, y_train, y_test = fit_pipeline()

    pred = pipe.predict(X_test)
    dummy = np.full(len(y_test), y_train.mean())
    metrics = {
        "model": "Gradient Boosting",
        "params": BEST_PARAMS,
        "n_features": len(SELECTED_FEATURES),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_r2": float(r2_score(y_test, pred)),
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "dummy_mae": float(mean_absolute_error(y_test, dummy)),
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    # the app expects a dictionary: {"pipeline": ..., "schema": ...}
    joblib.dump({"pipeline": pipe, "schema": build_schema(X_train)}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print("Saved ->", MODEL_PATH)
    for k, v in metrics.items():
        print(f"  {k:12s}: {v}")


if __name__ == "__main__":
    main()
