import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "liveqa_router_eval.csv"


TYPE_TO_INITIAL_DIFFICULTY = {
    "information": "easy",
    "prognosis": "moderate",
    "cause": "moderate",
    "symptom": "moderate",
    "diagnosis": "hard",
    "treatment": "hard",
    "contraindication": "hard",
    "medication": "hard",
    "resources": "easy",
}


def load_liveqa_records(dataset_name: str, filename: str) -> List[Dict[str, Any]]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: huggingface_hub. Run: pip install huggingface_hub"
        ) from exc

    jsonl_path = hf_hub_download(
        repo_id=dataset_name,
        filename=filename,
        repo_type="dataset",
    )

    records = []
    with open(jsonl_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    elif isinstance(value, list):
        text = "; ".join(clean_text(item) for item in value if clean_text(item))
    elif isinstance(value, dict):
        text = " ".join(clean_text(item) for item in value.values() if clean_text(item))
    else:
        text = str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def pick_value(row: Dict[str, Any], names: List[str]) -> Any:
    lower_map = {str(key).lower(): key for key in row.keys()}
    for name in names:
        key = lower_map.get(name.lower())
        if key is not None:
            return row.get(key)
    return None


def extract_reference_answer(row: Dict[str, Any]) -> str:
    reference_answers = pick_value(row, ["REFERENCE_ANSWERS", "ANSWERS"])

    if isinstance(reference_answers, list):
        answer_texts = []
        for item in reference_answers:
            if isinstance(item, dict):
                text = (
                    item.get("ANSWER")
                    or item.get("__text")
                    or item.get("answer")
                    or item.get("text")
                    or item.get("body")
                )
                text = clean_text(text)
                if text:
                    answer_texts.append(text)
            else:
                text = clean_text(item)
                if text:
                    answer_texts.append(text)
        if answer_texts:
            return "\n\n".join(answer_texts)

    return clean_text(pick_value(row, ["REFERENCE_ANSWER", "ANSWER", "answer"]))


def build_patient_input(row: Dict[str, Any]) -> str:
    subject = clean_text(
        pick_value(row, ["ORIGINAL_QUESTION_SUBJECT", "SUBJECT", "subject"])
    )
    message = clean_text(
        pick_value(
            row,
            [
                "ORIGINAL_QUESTION_MESSAGE",
                "MESSAGE",
                "message",
                "question",
                "QUESTION",
                "input",
            ],
        )
    )
    if subject and message:
        return f"{subject}\n\n{message}"
    return message or subject


def infer_initial_difficulty(question_type: str, question: str) -> str:
    question_type_lower = question_type.lower()
    for label, difficulty in TYPE_TO_INITIAL_DIFFICULTY.items():
        if label in question_type_lower:
            return difficulty

    question_lower = question.lower()
    if any(term in question_lower for term in ["diagnose", "diagnosis", "dose", "dosage"]):
        return "hard"
    if any(term in question_lower for term in ["treatment", "medication", "medicine", "drug"]):
        return "hard"
    if len(question.split()) > 60:
        return "moderate"
    return "easy"


def infer_initial_expected_route(initial_difficulty: str) -> str:
    return "prism_then_med_gemini" if initial_difficulty == "hard" else "local_only"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="hyesunyun/liveqa_medical_trec2017")
    parser.add_argument("--filename", default="test.jsonl")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    args = parser.parse_args()

    records = load_liveqa_records(args.dataset, args.filename)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "case_id",
        "source",
        "dataset",
        "filename",
        "question_id",
        "sub_question_id",
        "patient_input",
        "reference_answer",
        "question_focus",
        "question_type",
        "initial_difficulty",
        "initial_expected_route",
        "manual_difficulty",
        "manual_expected_route",
        "manual_review_note",
    ]

    rows = []
    skipped = 0
    for row in records:
        if args.limit and len(rows) >= args.limit:
            break

        patient_input = build_patient_input(row)
        reference_answer = extract_reference_answer(row)
        if not patient_input or not reference_answer:
            skipped += 1
            continue

        question_type = clean_text(pick_value(row, ["ANNOTATIONS_TYPE", "type"]))
        initial_difficulty = infer_initial_difficulty(question_type, patient_input)

        rows.append(
            {
                "case_id": f"liveqa_{len(rows) + 1:04d}",
                "source": "LiveQA_TREC2017",
                "dataset": args.dataset,
                "filename": args.filename,
                "question_id": clean_text(pick_value(row, ["QUESTION_ID", "question_id"])),
                "sub_question_id": clean_text(
                    pick_value(row, ["SUB_QUESTION_ID", "sub_question_id"])
                ),
                "patient_input": patient_input,
                "reference_answer": reference_answer,
                "question_focus": clean_text(
                    pick_value(row, ["ANNOTATIONS_FOCUS", "focus"])
                ),
                "question_type": question_type,
                "initial_difficulty": initial_difficulty,
                "initial_expected_route": infer_initial_expected_route(initial_difficulty),
                "manual_difficulty": "",
                "manual_expected_route": "",
                "manual_review_note": (
                    "Optional: fill manual_difficulty and manual_expected_route after review. "
                    "If empty, the judge script derives them."
                ),
            }
        )

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Loaded {len(records)} raw LiveQA records.")
    print(f"Skipped {skipped} records without question or reference answer.")
    print(f"Saved {len(rows)} LiveQA evaluation cases to: {output_path}")


if __name__ == "__main__":
    main()
