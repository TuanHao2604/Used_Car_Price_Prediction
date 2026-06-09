from pathlib import Path
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "car_price_prediction.csv"
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "car_price_prediction.csv"


def main():
    df = pd.read_csv(RAW_DATA_PATH)

    print(df.head())
    print(df.shape)
    print(df.info())
    print(df.describe())

    # xoa null
    df = df.dropna()
    # xoa trung lap
    df = df.drop_duplicates()
    # xoa cot khong can thiet
    df = df.drop(columns=["Car ID"])

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    # luu du lieu da xu ly
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Saved processed data to {PROCESSED_DATA_PATH}")


if __name__ == "__main__":
    main()
