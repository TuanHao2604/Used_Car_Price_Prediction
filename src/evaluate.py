import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "car_price_prediction.csv"
MODELS_DIR = ROOT_DIR / "models"
EVALUATION_PATH = ROOT_DIR / "reports" / "evaluation_metrics.json"
TARGET_COLUMN = "Price"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def model_display_name(model_path):
    return model_path.stem.replace("_", " ").title()


def evaluate_model(model_path, X_test, y_test):
    model = joblib.load(model_path)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    return {
        "MSE": float(mse),
        "RMSE": float(mse**0.5),
        "R2": float(r2_score(y_test, y_pred)),
        "MAE": float(mean_absolute_error(y_test, y_pred)),
    }


def main():
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed data not found: {PROCESSED_DATA_PATH}. "
            "Run src/data_preprocessing.py first."
        )

    if not MODELS_DIR.exists():
        raise FileNotFoundError(f"Models folder not found: {MODELS_DIR}. Run src/train.py first.")

    all_model_paths = sorted(MODELS_DIR.glob("*.joblib"))
    model_paths = [
        model_path
        for model_path in all_model_paths
        if model_path.name != "best_model.joblib"
    ]
    if not model_paths:
        model_paths = all_model_paths
    if not model_paths:
        raise FileNotFoundError(f"No .joblib models found in {MODELS_DIR}. Run src/train.py first.")

    df = pd.read_csv(PROCESSED_DATA_PATH)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    results = {
        model_display_name(model_path): evaluate_model(model_path, X_test, y_test)
        for model_path in model_paths
    }

    best_model = max(results, key=lambda name: results[name]["R2"])
    report = {
        "target_column": TARGET_COLUMN,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "best_model": best_model,
        "results": results,
    }

    EVALUATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVALUATION_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    results_df = pd.DataFrame.from_dict(results, orient="index")
    print(results_df.sort_values("R2", ascending=False))
    print(f"Best model: {best_model}")
    print(f"Saved evaluation metrics to {EVALUATION_PATH}")


if __name__ == "__main__":
    main()
