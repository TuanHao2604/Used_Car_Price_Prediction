import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "car_price_prediction.csv"
MODELS_DIR = ROOT_DIR / "models"
METRICS_PATH = ROOT_DIR / "reports" / "metrics.json"
TARGET_COLUMN = "Price"


def build_pipeline(model, numeric_features, categorical_features):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def main():
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed data not found: {PROCESSED_DATA_PATH}. "
            "Run src/data_preprocessing.py first."
        )

    df = pd.read_csv(PROCESSED_DATA_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=100.0, max_iter=100000, tol=1e-3),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    results = {}
    best_model_name = None
    best_r2 = float("-inf")

    for name, estimator in models.items():
        pipeline = build_pipeline(estimator, numeric_features, categorical_features)
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)

        results[name] = {
            "MSE": float(mse),
            "RMSE": float(mse**0.5),
            "R2": float(r2),
            "MAE": float(mae),
        }

        model_path = MODELS_DIR / f"{name.replace(' ', '_').lower()}.joblib"
        joblib.dump(pipeline, model_path)

        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            joblib.dump(pipeline, MODELS_DIR / "best_model.joblib")

    metrics = {
        "target_column": TARGET_COLUMN,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "best_model": best_model_name,
        "results": results,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    results_df = pd.DataFrame.from_dict(results, orient="index")
    print(results_df.sort_values("R2", ascending=False))
    print(f"Best model: {best_model_name}")
    print(f"Saved models to {MODELS_DIR}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
