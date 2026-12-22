"""Shared logic: data cleaning, feature engineering and the full ML pipeline.

Keeping these functions in a .py file (not in the notebook) is what allows the saved
pipeline (models/model.pkl) to be loaded again by the Streamlit app.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "model.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"

TARGET = "price"
RENAME_MAP = {
    "Name": "name", "Age": "age", "Country": "country", "Role": "role", "Matches": "matches",
    "Experience ( in Yrs)": "experience_yrs", "Runs": "runs", "Strike_Rate": "strike_rate",
    "Wickets": "wickets", "Economy": "economy", "Average": "average",
    "Team_Preference": "team", "Auction_Price ( in Cr )": "price",
}

ROLES = ["Batter", "Bowler", "Allrounder", "Wicketkeeper"]
MAIN_COUNTRIES = ["India", "Australia", "England", "South Africa", "Sri Lanka", "West Indies"]
MAIN_TEAMS = ["CSK", "DC", "GT", "KKR", "LSG", "MI", "PBKS", "RCB", "RR", "SRH"]

BASE_NUMERIC = ["age", "matches", "experience_yrs", "runs", "strike_rate", "wickets", "economy", "average"]
SCALE_COLS = BASE_NUMERIC + ["runs_per_match", "wickets_per_match", "matches_per_year",
                             "runs_vs_role_avg", "wickets_vs_role_avg", "career_start_age"]

# Result of Sprint 3 (feature selection and hyper-parameter tuning)
SELECTED_FEATURES = [
    "age", "matches", "runs", "strike_rate", "wickets", "economy", "average",
    "runs_per_match", "wickets_per_match", "matches_per_year", "runs_vs_role_avg",
    "wickets_vs_role_avg", "career_start_age", "is_bowling_role",
    "country_Other", "country_West Indies",
    "team_GT", "team_KKR", "team_LSG", "team_MI", "team_PBKS", "team_RCB", "team_RR", "team_SRH",
]
BEST_PARAMS = {"n_estimators": 50, "min_samples_leaf": 10, "max_depth": 2, "learning_rate": 0.01}


def find_raw_csv() -> Path:
    """Find the original IPL auction CSV inside the data/ folder."""
    for p in sorted(DATA_DIR.glob("*.csv")):
        if "performance_analytics" in p.name.lower():
            return p
    raise FileNotFoundError("Put the original IPL_Auction_Player_Performance_Analytics.csv inside the data/ folder.")


def load_clean_data(path=None) -> pd.DataFrame:
    """Load the CSV, standardise column names, drop `name` and duplicates, cap `matches`."""
    df = pd.read_csv(path or find_raw_csv()).rename(columns=RENAME_MAP)
    df = df.drop(columns=["name"]).drop_duplicates().reset_index(drop=True)
    q1, q3 = df["matches"].quantile([0.25, 0.75])
    df["matches"] = df["matches"].clip(upper=int(q3 + 1.5 * (q3 - q1)))
    return df


def add_features(X, role_means):
    """Pipeline step A: group rare categories and create the engineered features."""
    X = X.copy()
    X["role"] = X["role"].astype(str)
    X["country"] = X["country"].astype(str).where(X["country"].astype(str).isin(MAIN_COUNTRIES), "Other")
    X["team"] = X["team"].astype(str).where(X["team"].astype(str).isin(MAIN_TEAMS), "Other")
    X["runs_per_match"] = X["runs"] / X["matches"].clip(lower=1)
    X["wickets_per_match"] = X["wickets"] / X["matches"].clip(lower=1)
    X["matches_per_year"] = X["matches"] / X["experience_yrs"].clip(lower=1)
    X["runs_vs_role_avg"] = X["runs"] - X["role"].map(role_means["runs"])
    X["wickets_vs_role_avg"] = X["wickets"] - X["role"].map(role_means["wickets"])
    X["career_start_age"] = X["age"] - X["experience_yrs"]
    X["is_indian"] = (X["country"] == "India").astype(int)
    X["is_bowling_role"] = X["role"].isin(["Bowler", "Allrounder"]).astype(int)
    return X


def select_columns(X, cols):
    """Pipeline step C: keep only the selected features."""
    return X[cols]


def compute_role_means(X_train: pd.DataFrame) -> pd.DataFrame:
    return X_train.assign(role=X_train["role"].astype(str)).groupby("role")[["runs", "wickets"]].mean()


def build_pipeline(role_means) -> Pipeline:
    """Raw player row in -> auction price (Cr) out."""
    preprocess = ColumnTransformer(
        [
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
             ["role", "country", "team"]),
            ("num", StandardScaler(), SCALE_COLS),
            ("bin", "passthrough", ["is_indian", "is_bowling_role"]),
        ],
        verbose_feature_names_out=False,
    )
    pipe = Pipeline([
        ("features", FunctionTransformer(add_features, kw_args={"role_means": role_means})),
        ("preprocess", preprocess),
        ("select", FunctionTransformer(select_columns, kw_args={"cols": SELECTED_FEATURES})),
        ("model", GradientBoostingRegressor(random_state=42, **BEST_PARAMS)),
    ])
    pipe.set_output(transform="pandas")
    return pipe
