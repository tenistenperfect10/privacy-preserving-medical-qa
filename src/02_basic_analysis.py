import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data/diabetes.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    return df


def basic_statistics(df):
    statistics = {
        "shape": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
        },
        "columns": df.columns.tolist(),
        "missing_values": df.isnull().sum().to_dict(),
        "outcome_distribution": df["Outcome"].value_counts().to_dict(),
        "description": df.describe().to_dict(),
    }

    with open(OUTPUT_DIR / "stat_summary.json", "w", encoding="utf-8") as f:
        json.dump(statistics, f, indent=4)

    return statistics


def train_logistic_regression(df):
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    matrix = confusion_matrix(y_test, y_pred).tolist()

    feature_importance = {
        feature: float(coef)
        for feature, coef in zip(X.columns, model.coef_[0])
    }

    results = {
        "model": "Logistic Regression",
        "target": "Outcome",
        "accuracy": float(accuracy),
        "classification_report": report,
        "confusion_matrix": matrix,
        "feature_importance": feature_importance,
    }

    with open(OUTPUT_DIR / "model_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    return results


def main():
    df = load_data()

    print("Dataset loaded.")
    print("Shape:", df.shape)

    statistics = basic_statistics(df)
    model_results = train_logistic_regression(df)

    print("\nBasic statistics saved to:")
    print(OUTPUT_DIR / "stat_summary.json")

    print("\nModel results saved to:")
    print(OUTPUT_DIR / "model_results.json")

    print("\nModel accuracy:")
    print(model_results["accuracy"])

    print("\nFeature importance:")
    for feature, value in model_results["feature_importance"].items():
        print(f"{feature}: {value:.4f}")


if __name__ == "__main__":
    main()