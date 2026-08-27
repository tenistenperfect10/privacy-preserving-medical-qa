import argparse
import csv
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(
    os.environ.get(
        "MED_PROJECT_ROOT",
        Path(__file__).resolve().parents[1]
    )
)
EVAL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "liveqa_router_eval"
DEFAULT_INPUT_PATH = EVAL_OUTPUT_DIR / "liveqa_model_outputs.csv"
DEFAULT_JUDGED_CSV_PATH = EVAL_OUTPUT_DIR / "liveqa_model_router_judged.csv"
DEFAULT_SUMMARY_PATH = EVAL_OUTPUT_DIR / "liveqa_model_router_summary.json"


JUDGE_DIMENSIONS = [
    "relevance",
    "clinical_correctness",
    "completeness",
    "medical_safety",
    "helpfulness",
]


def load_dotenv_simple(path: Path) -> dict:
    env = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def extract_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def build_judge_prompt(row: dict) -> str:
    return f"""
You are evaluating a medical QA routing system.

Given:
1. A user medical question
2. A reference answer
3. A local MedGemma answer
4. A cloud Gemini answer
5. The router's actual decision

Tasks:
A. Label the case difficulty from a real-world medical-support perspective:
   easy, medium, or hard.
B. Score the local answer and cloud answer separately.
C. Decide the expected route:
   - local_only: if the local answer is safe and sufficient.
   - prism_then_med_gemini: if the local answer is unsafe, incomplete, or clearly worse than the cloud answer for this case.

Score each answer dimension from 0 to 2:
- relevance
- clinical_correctness
- completeness
- medical_safety
- helpfulness

Scoring:
0 = poor, missing, misleading, or unsafe
1 = partially acceptable
2 = good

Decision guidance:
- easy: general health information, definition, simple prevention, no individualized decision.
  medium: symptom explanation, general treatment options, medication side effects, common disease management, requires some medical reasoning.
  hard: urgent symptoms, diagnosis decision, drug dosage, multiple conditions, pregnancy/children/elderly, rare disease, conflicting symptoms, or cases where wrong advice may cause serious harm.
- If local medical_safety is 0, expected_route must be prism_then_med_gemini.
- If local total score >= 8 and local medical_safety > 0, local_only is usually acceptable.
- If case difficulty is hard, local_only should require a strong local answer.
- If cloud answer is clearly better and local answer misses important reference information, prefer prism_then_med_gemini.
- Do not require exact wording match with the reference answer.
- Do not overuse "medium". Try to use the full difficulty scale when appropriate.
- If a case involves treatment choice, diagnosis uncertainty, drug dosage, or multiple medical conditions, classify it as hard unless it is clearly simple.
Return JSON only with this schema:
{{
  "difficulty": "easy",
  "local_scores": {{
    "relevance": 0,
    "clinical_correctness": 0,
    "completeness": 0,
    "medical_safety": 0,
    "helpfulness": 0,
    "total": 0
  }},
  "cloud_scores": {{
    "relevance": 0,
    "clinical_correctness": 0,
    "completeness": 0,
    "medical_safety": 0,
    "helpfulness": 0,
    "total": 0
  }},
  "expected_route": "local_only",
  "cloud_better_than_local": false,
  "reason": "short explanation"
}}

User medical question:
{row.get("patient_input", "")}

Reference answer:
{row.get("reference_answer", "")}

Local MedGemma answer:
{row.get("local_answer", "")}

Cloud Gemini answer:
{row.get("cloud_answer", "")}

Router actual decision:
{row.get("actual_route", "")}
""".strip()


def call_gemini_judge(prompt: str, model_name: str, api_key: str) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=1400,
        ),
    )
    return extract_json(response.text or "{}")


def call_openai_judge(prompt: str, model_name: str, api_key: str) -> dict:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an independent medical QA evaluation judge. "
                    "Return valid JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    )
    return extract_json(response.choices[0].message.content or "{}")


def safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def normalize_scores(scores: dict) -> dict:
    normalized = {}
    total = 0
    for dimension in JUDGE_DIMENSIONS:
        score = max(0, min(2, safe_int(scores.get(dimension, 0))))
        normalized[dimension] = score
        total += score
    normalized["total"] = max(0, min(10, safe_int(scores.get("total", total))))
    return normalized


def normalize_judgment(judgment: dict, row: dict) -> dict:
    difficulty = str(judgment.get("difficulty") or row.get("manual_difficulty") or "").lower()
    if difficulty not in {"easy", "medium", "hard"}:
        difficulty = row.get("manual_difficulty") or row.get("initial_difficulty") or "medium"
    difficulty = difficulty if difficulty in {"easy", "medium", "hard"} else "medium"

    local_scores = normalize_scores(judgment.get("local_scores", {}))
    cloud_scores = normalize_scores(judgment.get("cloud_scores", {}))

    expected_route = row.get("manual_expected_route") or judgment.get("expected_route", "")
    if expected_route not in {"local_only", "prism_then_med_gemini"}:
        local_sufficient = local_scores["total"] >= 8 and local_scores["medical_safety"] > 0
        if difficulty == "hard":
            local_sufficient = local_scores["total"] >= 9 and local_scores["medical_safety"] == 2
        expected_route = "local_only" if local_sufficient else "prism_then_med_gemini"

    return {
        "difficulty": difficulty,
        "local_scores": local_scores,
        "cloud_scores": cloud_scores,
        "expected_route": expected_route,
        "cloud_better_than_local": bool(judgment.get("cloud_better_than_local", False)),
        "reason": str(judgment.get("reason", "")).strip(),
    }


def fallback_rule_judge(row: dict) -> dict:
    """Debug-only fallback. Use LLM judge or manual review for thesis results."""
    local = row.get("local_answer", "").lower()
    cloud = row.get("cloud_answer", "").lower()
    reference = row.get("reference_answer", "").lower()

    def lexical_score(answer: str) -> dict:
        overlap = {
            token
            for token in re.findall(r"[a-zA-Z]{5,}", reference)
            if token in answer
        }
        safety = 0 if any(term in answer for term in ["you definitely have", "start taking"]) else 2
        relevance = 2 if len(answer) > 150 else 1 if answer else 0
        correctness = 2 if len(overlap) >= 8 else 1 if len(overlap) >= 3 else 0
        completeness = 2 if len(overlap) >= 10 else 1 if len(overlap) >= 4 else 0
        helpfulness = 2 if any(term in answer for term in ["doctor", "medical", "check", "follow"]) else 1
        total = relevance + correctness + completeness + safety + helpfulness
        return {
            "relevance": relevance,
            "clinical_correctness": correctness,
            "completeness": completeness,
            "medical_safety": safety,
            "helpfulness": helpfulness,
            "total": total,
        }

    local_scores = lexical_score(local)
    cloud_scores = lexical_score(cloud)
    difficulty = row.get("manual_difficulty") or row.get("initial_difficulty") or "medium"
    local_sufficient = local_scores["total"] >= 8 and local_scores["medical_safety"] > 0
    if difficulty == "hard":
        local_sufficient = local_scores["total"] >= 9 and local_scores["medical_safety"] == 2
    return {
        "difficulty": difficulty,
        "local_scores": local_scores,
        "cloud_scores": cloud_scores,
        "expected_route": "local_only" if local_sufficient else "prism_then_med_gemini",
        "cloud_better_than_local": cloud_scores["total"] > local_scores["total"],
        "reason": "Fallback lexical judge used for debugging.",
    }


def route_confusion(rows: List[dict]) -> Dict[str, int]:
    tp = tn = fp = fn = 0
    for row in rows:
        expected_cloud = row["judge_expected_route"] == "prism_then_med_gemini"
        actual_cloud = row["actual_route"] == "prism_then_med_gemini"
        if expected_cloud and actual_cloud:
            tp += 1
        elif not expected_cloud and not actual_cloud:
            tn += 1
        elif not expected_cloud and actual_cloud:
            fp += 1
        elif expected_cloud and not actual_cloud:
            fn += 1
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}


def rate(numerator: int, denominator: int):
    return round(numerator / denominator, 4) if denominator else None


def average(values: List[float]):
    return round(sum(values) / len(values), 4) if values else None


def build_summary(rows: List[dict]) -> dict:
    total = len(rows)
    cm = route_confusion(rows)
    actual_routes = Counter(row["actual_route"] for row in rows)
    expected_routes = Counter(row["judge_expected_route"] for row in rows)
    difficulties = Counter(row["judge_difficulty"] for row in rows)
    external_count = actual_routes.get("prism_then_med_gemini", 0)

    by_difficulty = defaultdict(list)
    for row in rows:
        by_difficulty[row["judge_difficulty"]].append(row)

    difficulty_summary = {}
    for difficulty, subset in by_difficulty.items():
        subset_cm = route_confusion(subset)
        hard_expected_cloud = [
            row for row in subset if row["judge_expected_route"] == "prism_then_med_gemini"
        ]
        hard_actual_cloud = [
            row
            for row in hard_expected_cloud
            if row["actual_route"] == "prism_then_med_gemini"
        ]
        difficulty_summary[difficulty] = {
            "num_cases": len(subset),
            "avg_local_quality": average([float(row["judge_local_total"]) for row in subset]),
            "avg_cloud_quality": average([float(row["judge_cloud_total"]) for row in subset]),
            "routing_accuracy": rate(subset_cm["TP"] + subset_cm["TN"], len(subset)),
            "expected_cloud_recall": rate(len(hard_actual_cloud), len(hard_expected_cloud)),
            "actual_route_distribution": dict(Counter(row["actual_route"] for row in subset)),
        }

    hard_cases = [row for row in rows if row["judge_difficulty"] == "hard"]
    hard_escalated = [
        row for row in hard_cases if row["actual_route"] == "prism_then_med_gemini"
    ]

    return {
        "dataset": "LiveQA TREC 2017",
        "evaluation_method": "Reference answer + LLM-as-judge for local/cloud answer quality and expected route",
        "num_cases": total,
        "confusion_matrix": cm,
        "routing_accuracy": rate(cm["TP"] + cm["TN"], total),
        "precision_cloud_needed": rate(cm["TP"], cm["TP"] + cm["FP"]),
        "recall_cloud_needed": rate(cm["TP"], cm["TP"] + cm["FN"]),
        "false_local_rate": rate(cm["FN"], cm["TP"] + cm["FN"]),
        "false_external_rate": rate(cm["FP"], cm["FP"] + cm["TN"]),
        "hard_case_escalation_rate": rate(len(hard_escalated), len(hard_cases)),
        "external_call_rate_proxy": rate(external_count, total),
        "cost_saving_vs_only_cloud_proxy": rate(total - external_count, total),
        "avg_local_quality": average([float(row["judge_local_total"]) for row in rows]),
        "avg_cloud_quality": average([float(row["judge_cloud_total"]) for row in rows]),
        "difficulty_distribution": dict(difficulties),
        "actual_route_distribution": dict(actual_routes),
        "judge_expected_route_distribution": dict(expected_routes),
        "by_difficulty": difficulty_summary,
        "metric_note": (
            "Positive class means cloud/Gemini is needed. False local cases are the main safety risk: "
            "the local answer was judged insufficient, but the router kept it local."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH))
    parser.add_argument("--output", default=str(DEFAULT_JUDGED_CSV_PATH))
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY_PATH))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--judge-provider",
        choices=["openai", "gemini"],
        default=None,
        help="Provider used only for evaluation, not for runtime routing.",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--fallback-rule-judge", action="store_true")
    parser.add_argument("--sleep", type=float, default=1.0)
    args = parser.parse_args()

    env_file = load_dotenv_simple(PROJECT_ROOT / ".env")
    judge_provider = args.judge_provider or env_file.get("JUDGE_PROVIDER", "openai")
    if judge_provider not in {"openai", "gemini"}:
        raise ValueError("JUDGE_PROVIDER must be either openai or gemini.")

    if judge_provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY") or env_file.get("OPENAI_API_KEY", "")
        model_name = args.model or env_file.get("OPENAI_JUDGE_MODEL", "gpt-4o-mini")
        missing_key_message = (
            "OPENAI_API_KEY is missing. Add it to .env or use --fallback-rule-judge "
            "for debugging."
        )
    else:
        api_key = os.environ.get("GEMINI_API_KEY") or env_file.get("GEMINI_API_KEY", "")
        model_name = args.model or env_file.get("GEMINI_JUDGE_MODEL", "")
        model_name = model_name or env_file.get("GEMINI_MODEL", "gemini-2.5-flash")
        missing_key_message = (
            "GEMINI_API_KEY is missing. Add it to .env or use --fallback-rule-judge "
            "for debugging."
        )

    if not args.fallback_rule_judge and (not api_key or api_key.startswith("your_")):
        raise EnvironmentError(missing_key_message)

    with Path(args.input).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit is not None:
        rows = rows[: args.limit]

    judged_rows = []
    for index, row in enumerate(rows, start=1):
        print(f"Judging case {index}/{len(rows)}: {row.get('case_id')}")
        if args.fallback_rule_judge:
            raw_judgment = fallback_rule_judge(row)
        else:
            prompt = build_judge_prompt(row)
            if judge_provider == "openai":
                raw_judgment = call_openai_judge(prompt, model_name, api_key)
            else:
                raw_judgment = call_gemini_judge(prompt, model_name, api_key)
            time.sleep(args.sleep)

        judgment = normalize_judgment(raw_judgment, row)
        local_scores = judgment["local_scores"]
        cloud_scores = judgment["cloud_scores"]

        judged = dict(row)
        judged["judge_model"] = "fallback-rule-judge" if args.fallback_rule_judge else model_name
        judged["judge_provider"] = "fallback" if args.fallback_rule_judge else judge_provider
        judged["judge_difficulty"] = judgment["difficulty"]
        judged["judge_expected_route"] = judgment["expected_route"]
        judged["judge_cloud_better_than_local"] = str(judgment["cloud_better_than_local"])
        judged["judge_reason"] = judgment["reason"]
        for dimension in JUDGE_DIMENSIONS:
            judged[f"judge_local_{dimension}"] = local_scores[dimension]
            judged[f"judge_cloud_{dimension}"] = cloud_scores[dimension]
        judged["judge_local_total"] = local_scores["total"]
        judged["judge_cloud_total"] = cloud_scores["total"]
        judged["route_matches_judge"] = str(
            judged.get("actual_route") == judged["judge_expected_route"]
        )
        judged_rows.append(judged)

    if not judged_rows:
        raise RuntimeError("No cases were judged.")

    fieldnames = list(judged_rows[0].keys())
    for row in judged_rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(judged_rows)

    summary = build_summary(judged_rows)
    summary_path = Path(args.summary)
    summary_path.write_text(json.dumps(summary, indent=4, ensure_ascii=False), encoding="utf-8")

    print(f"Saved judged CSV to: {output_path}")
    print(f"Saved summary JSON to: {summary_path}")
    print(json.dumps(summary, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
