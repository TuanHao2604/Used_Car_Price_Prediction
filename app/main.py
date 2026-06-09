from functools import lru_cache
from pathlib import Path
import sys

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.predict import DEFAULT_MODEL_PATH, FEATURE_COLUMNS  # noqa: E402


app = FastAPI(
    title="Used Car Price Prediction API",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


class CarFeatures(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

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


@lru_cache(maxsize=1)
def get_model():
    if not DEFAULT_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {DEFAULT_MODEL_PATH}. Run src/train.py first.")

    return joblib.load(DEFAULT_MODEL_PATH)


@app.post("/predict", response_model=PredictionResponse)
def predict(car: CarFeatures):
    try:
        model = get_model()
        input_df = pd.DataFrame([car.to_model_row()], columns=FEATURE_COLUMNS)
        prediction = model.predict(input_df[FEATURE_COLUMNS])[0]
        return {"predicted_price": float(prediction)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
