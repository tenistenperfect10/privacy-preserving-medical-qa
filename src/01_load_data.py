import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/diabetes.csv")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully.")
    print("=" * 50)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nBasic statistics:")
    print(df.describe())

    print("\nOutcome distribution:")
    print(df["Outcome"].value_counts())


if __name__ == "__main__":
    main()