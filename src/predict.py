"""Load the saved pipeline and predict an auction price (in Crore INR) for one player.

    python src/predict.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd

from src.preprocessing import MODEL_PATH

_model = None


def load_model(path=MODEL_PATH):
    global _model
    if _model is None:
        obj = joblib.load(path)
        _model = obj["pipeline"] if isinstance(obj, dict) else obj    # model.pkl holds {"pipeline", "schema"}
    return _model


def predict_price(player: dict) -> float:
    """`player` needs: age, country, role, matches, experience_yrs, runs,
    strike_rate, wickets, economy, average, team."""
    return float(load_model().predict(pd.DataFrame([player]))[0])


if __name__ == "__main__":
    demo = dict(age=29, country="India", role="Allrounder", matches=120, experience_yrs=8,
                runs=3200, strike_rate=135.0, wickets=95, economy=7.8, average=32.0, team="MI")
    print(f"Predicted auction price: {predict_price(demo):.2f} Cr")
