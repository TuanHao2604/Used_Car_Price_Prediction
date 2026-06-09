import argparse
from pathlib import Path

import joblib
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "car_price_prediction.csv"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "reports" / "predictions.csv"
TARGET_COLUMN = "Price"
FEATURE_COLUMNS = [
    "Brand",
    "Year",
    "Engine Size",
    "Fuel Type",
    "Transmission",
    "Mileage",
    "Condition",
    "Model",
]


def load_model(model_path=DEFAULT_MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run src/train.py first.")

    return joblib.load(model_path)


def validate_columns(df):
    missing_columns = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def predict_price(input_data, model_path=DEFAULT_MODEL_PATH):
    model = load_model(model_path)
    df = pd.DataFrame([input_data]) if isinstance(input_data, dict) else input_data.copy()
    validate_columns(df)

    predictions = model.predict(df[FEATURE_COLUMNS])
    return predictions


def get_sample_input():
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed data not found: {PROCESSED_DATA_PATH}. "
            "Run src/data_preprocessing.py first."
        )

    df = pd.read_csv(PROCESSED_DATA_PATH)
    return df.drop(columns=[TARGET_COLUMN]).iloc[[0]]


def build_parser():
    parser = argparse.ArgumentParser(description="Predict used car price.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--brand")
    parser.add_argument("--year", type=int)
    parser.add_argument("--engine-size", type=float)
    parser.add_argument("--fuel-type")
    parser.add_argument("--transmission")
    parser.add_argument("--mileage", type=int)
    parser.add_argument("--condition")
    parser.add_argument("--car-model", dest="car_model")
    return parser


def input_from_args(args):
    values = {
        "Brand": args.brand,
        "Year": args.year,
        "Engine Size": args.engine_size,
        "Fuel Type": args.fuel_type,
        "Transmission": args.transmission,
        "Mileage": args.mileage,
        "Condition": args.condition,
        "Model": args.car_model,
    }

    provided_values = {key: value for key, value in values.items() if value is not None}
    if not provided_values:
        return None

    missing_values = [key for key, value in values.items() if value is None]
    if missing_values:
        raise ValueError(f"Missing arguments for single prediction: {missing_values}")

    return pd.DataFrame([values])


def main():
    args = build_parser().parse_args()

    if args.input_csv:
        input_df = pd.read_csv(args.input_csv)
        validate_columns(input_df)
        predictions = predict_price(input_df, args.model_path)

        output_df = input_df.copy()
        output_df["Predicted Price"] = predictions
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        output_df.to_csv(args.output_csv, index=False)

        print(output_df.head())
        print(f"Saved predictions to {args.output_csv}")
        return

    input_df = input_from_args(args)
    if input_df is None:
        input_df = get_sample_input()

    predictions = predict_price(input_df, args.model_path)
    result_df = input_df.copy()
    result_df["Predicted Price"] = predictions

    print(result_df)


if __name__ == "__main__":
    main()
