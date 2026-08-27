import json
from pathlib import Path


STAT_PATH = Path("outputs/stat_summary.json")
MODEL_PATH = Path("outputs/model_results.json")
OUTPUT_PATH = Path("outputs/medical_summary.txt")


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    stat = load_json(STAT_PATH)
    model = load_json(MODEL_PATH)

    rows = stat["shape"]["rows"]
    columns = stat["shape"]["columns"]
    outcome_distribution = stat["outcome_distribution"]
    accuracy = model["accuracy"]
    feature_importance = model["feature_importance"]

    sorted_features = sorted(
        feature_importance.items(),
        key=lambda item: abs(item[1]),
        reverse=True
    )

    top_features = sorted_features[:5]

    summary_lines = []

    summary_lines.append("Aggregated Medical Data Summary")
    summary_lines.append("=" * 50)
    summary_lines.append("")
    summary_lines.append(
        f"The dataset contains {rows} patient records and {columns} variables."
    )
    summary_lines.append("")
    summary_lines.append("Prediction task:")
    summary_lines.append(
        "The task is to predict diabetes outcome based on medical indicators."
    )
    summary_lines.append("")
    summary_lines.append("Outcome distribution:")
    for label, count in outcome_distribution.items():
        summary_lines.append(f"- Outcome {label}: {count} records")

    summary_lines.append("")
    summary_lines.append("Model:")
    summary_lines.append("- Logistic Regression was used as the baseline model.")
    summary_lines.append(f"- Test accuracy: {accuracy:.4f}")

    summary_lines.append("")
    summary_lines.append("Most influential features according to the model:")
    for feature, value in top_features:
        direction = "positive" if value > 0 else "negative"
        summary_lines.append(
            f"- {feature}: {direction} association with diabetes outcome "
            f"(coefficient = {value:.4f})"
        )

    summary_lines.append("")
    summary_lines.append("Note:")
    summary_lines.append(
        "This file contains aggregated analysis results. "
        "It is not the final privacy-protected prompt. "
        "PRISM-style sensitivity profiling and two-layer privacy protection "
        "will be applied in later steps."
    )

    OUTPUT_PATH.parent.mkdir(exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    print("Aggregated medical summary generated:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()