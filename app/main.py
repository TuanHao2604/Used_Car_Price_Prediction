from functools import lru_cache
from pathlib import Path
import sys

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.predict import DEFAULT_MODEL_PATH, FEATURE_COLUMNS  # noqa: E402


MODELS_DIR = ROOT_DIR / "models"

app = FastAPI(
    title="Used Car Price Prediction API",
    description="API du doan gia xe cu bang model da train trong thu muc models.",
    version="1.0.0",
)


class CarFeatures(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "brand": "Toyota",
                "year": 2020,
                "engine_size": 2.0,
                "fuel_type": "Petrol",
                "transmission": "Automatic",
                "mileage": 50000,
                "condition": "Used",
                "model": "Camry",
            }
        },
    )

    brand: str = Field(..., min_length=1)
    year: int = Field(..., ge=1900, le=2100)
    engine_size: float = Field(..., gt=0)
    fuel_type: str = Field(..., min_length=1)
    transmission: str = Field(..., min_length=1)
    mileage: int = Field(..., ge=0)
    condition: str = Field(..., min_length=1)
    car_model: str = Field(..., alias="model", min_length=1)

    def to_model_row(self):
        return {
            "Brand": self.brand,
            "Year": self.year,
            "Engine Size": self.engine_size,
            "Fuel Type": self.fuel_type,
            "Transmission": self.transmission,
            "Mileage": self.mileage,
            "Condition": self.condition,
            "Model": self.car_model,
        }


class PredictionResponse(BaseModel):
    predicted_price: float
    model_path: str


class BatchPredictionRequest(BaseModel):
    cars: list[CarFeatures]


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: list[float]
    model_path: str


class AllModelPredictionResponse(BaseModel):
    predictions: dict[str, float]


class BatchAllModelPredictionResponse(BaseModel):
    count: int
    predictions: list[dict[str, float]]


@lru_cache(maxsize=1)
def get_model():
    if not DEFAULT_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {DEFAULT_MODEL_PATH}. Run src/train.py first.")

    import joblib

    return joblib.load(DEFAULT_MODEL_PATH)


def model_display_name(model_path):
    return model_path.stem.replace("_", " ").title()


@lru_cache(maxsize=1)
def get_all_models():
    if not MODELS_DIR.exists():
        raise FileNotFoundError(f"Models folder not found: {MODELS_DIR}. Run src/train.py first.")

    model_paths = sorted(
        model_path
        for model_path in MODELS_DIR.glob("*.joblib")
        if model_path.name != "best_model.joblib"
    )
    if not model_paths:
        raise FileNotFoundError(f"No model files found in {MODELS_DIR}. Run src/train.py first.")

    import joblib

    return {
        model_display_name(model_path): joblib.load(model_path)
        for model_path in model_paths
    }


def predict_rows(rows):
    try:
        model = get_model()
        df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
        predictions = model.predict(df[FEATURE_COLUMNS])
        return [float(value) for value in predictions]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def predict_rows_with_all_models(rows):
    try:
        models = get_all_models()
        df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
        all_predictions = []

        for _, row in df[FEATURE_COLUMNS].iterrows():
            row_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
            all_predictions.append(
                {
                    model_name: float(model.predict(row_df)[0])
                    for model_name, model in models.items()
                }
            )

        return all_predictions
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/")
def root():
    return {
        "message": "Used Car Price Prediction API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
        "predict_all": "/predict-all",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_exists": DEFAULT_MODEL_PATH.exists(),
        "model_path": str(DEFAULT_MODEL_PATH),
    }


@app.get("/model-info")
def model_info():
    return {
        "model_path": str(DEFAULT_MODEL_PATH),
        "models_dir": str(MODELS_DIR),
        "feature_columns": FEATURE_COLUMNS,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(car: CarFeatures):
    prediction = predict_rows([car.to_model_row()])[0]
    return {
        "predicted_price": prediction,
        "model_path": str(DEFAULT_MODEL_PATH),
    }


@app.post("/predict-all", response_model=AllModelPredictionResponse)
def predict_all(car: CarFeatures):
    predictions = predict_rows_with_all_models([car.to_model_row()])[0]
    return {"predictions": predictions}


@app.post("/predict-batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    if not request.cars:
        raise HTTPException(status_code=400, detail="cars must not be empty")

    rows = [car.to_model_row() for car in request.cars]
    predictions = predict_rows(rows)
    return {
        "count": len(predictions),
        "predictions": predictions,
        "model_path": str(DEFAULT_MODEL_PATH),
    }


@app.post("/predict-batch-all", response_model=BatchAllModelPredictionResponse)
def predict_batch_all(request: BatchPredictionRequest):
    if not request.cars:
        raise HTTPException(status_code=400, detail="cars must not be empty")

    rows = [car.to_model_row() for car in request.cars]
    predictions = predict_rows_with_all_models(rows)
    return {
        "count": len(predictions),
        "predictions": predictions,
    }
