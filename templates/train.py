"""Train the pipeline, evaluate it on unseen data and save it.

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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.preprocessing import (BEST_PARAMS, METRICS_PATH, MODEL_PATH, SELECTED_FEATURES, TARGET,
                               build_pipeline, compute_role_means, load_clean_data)


def main():
    df = load_clean_data()
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipe = build_pipeline(compute_role_means(X_train))
    pipe.fit(X_train, y_train)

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
    joblib.dump(pipe, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print("Saved ->", MODEL_PATH)
    for k, v in metrics.items():
        print(f"  {k:12s}: {v}")


if __name__ == "__main__":
    main()
