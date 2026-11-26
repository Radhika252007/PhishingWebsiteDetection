from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import EXCLUDED_FEATURES, MODEL_FEATURES


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "processed_02_phishing.csv"
MODEL_PATH = ROOT / "app" / "model.joblib"
def train_and_save_model() -> Path:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Training data not found: {DATA_PATH}")

    frame = pd.read_csv(DATA_PATH)
    required = set(MODEL_FEATURES) | {"label"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Training data is missing columns: {', '.join(missing)}")

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )
    model.fit(frame.loc[:, MODEL_FEATURES], frame["label"].astype(int))

    artifact = {
        "model": model,
        "features": list(MODEL_FEATURES),
        "excluded_features": list(EXCLUDED_FEATURES),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    return MODEL_PATH


if __name__ == "__main__":
    print(f"Saved trained model to {train_and_save_model()}")
