import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PROJECT_ROOT = Path(
    os.environ.get(
        "MED_PROJECT_ROOT",
        Path(__file__).resolve().parents[1]
    )
)
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PATIENT_INPUT_PATH = OUTPUT_DIR / "current_patient_input.txt"
PRISM_REPORT_PATH = OUTPUT_DIR / "prism_patient_report.json"
PRISM_PROTECTED_PROMPT_PATH = OUTPUT_DIR / "prism_protected_patient_prompt.txt"
PRISM_MAPPING_PATH = OUTPUT_DIR / "prism_patient_mapping_private.json"

DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "liveqa_router_eval.csv"
EVAL_OUTPUT_DIR = OUTPUT_DIR / "liveqa_prism_eval"
RESULTS_CSV_PATH = EVAL_OUTPUT_DIR / "liveqa_prism_eval_results.csv"
SUMMARY_PATH = EVAL_OUTPUT_DIR / "liveqa_prism_eval_summary.json"
DEFAULT_LABEL_CACHE_DIR = OUTPUT_DIR / "liveqa_prism_eval_silver_labels"

PRISM_ARTIFACT_SOURCES = {
    "patient_input.txt": PATIENT_INPUT_PATH,
    "prism_report.json": PRISM_REPORT_PATH,
    "prism_protected_prompt.txt": PRISM_PROTECTED_PROMPT_PATH,
    "prism_mapping_private.json": PRISM_MAPPING_PATH,
}

PRISM_ARTIFACT_NAMES = list(PRISM_ARTIFACT_SOURCES.keys())

REQUIRED_PRIVACY_CATEGORIES = {
    "direct_identifier",
    "quasi_identifier",
}

KNOWN_PRIVACY_CATEGORIES = REQUIRED_PRIVACY_CATEGORIES | {
    "patient_specific_medical",
    "generic_medical_topic",
}


SILVER_LABEL_PATTERNS = [
    (r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "EMAIL"),
    (r"\b(?:\+?\d[\d\s().-]{7,}\d)\b", "PHONE_OR_ID"),
    (r"\b(?:SSN|social security number)\s*(?:is|=|:)?\s*\d{3}-\d{2}-\d{4}\b", "PHONE_OR_ID"),
    (r"\b(?:MRN|medical record number|record number|insurance id|policy number)\s*(?:is|=|:)?\s*[A-Z0-9-]{4,}\b", "PHONE_OR_ID"),
    (r"\b\d{1,3}\s*(?:years? old|yr old|yo)\b", "AGE"),
    (r"\b(?:i am|i'm|age|aged)\s+\d{1,3}\b", "AGE"),
    (r"\b(?:glucose|blood sugar)\s*(?:is|=|of)?\s*\d+(?:\.\d+)?\s*mg/dL\b", "MEDICAL_MEASUREMENT"),
    (r"\bfasting glucose\s*(?:is|=|of)?\s*\d+(?:\.\d+)?\s*mg/dL\b", "MEDICAL_MEASUREMENT"),
    (r"\bBMI\s*(?:is|=|of)?\s*\d+(?:\.\d+)?\b", "MEDICAL_MEASUREMENT"),
    (r"\bblood pressure\s*(?:is|=|of)?\s*\d{2,3}/\d{2,3}\b", "MEDICAL_MEASUREMENT"),
    (r"\b(?:temperature|fever)\s*(?:is|=|of)?\s*\d+(?:\.\d+)?\s*(?:c|f|deg c|deg f)\b", "MEDICAL_MEASUREMENT"),
    (r"\b(?:live in|from|located in)\s+((?-i:[A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+)?))(?=[,.;!?]|$)", "LOCATION"),
    (r"\[(?:NAME|PERSON|PATIENT_NAME)\]", "NAME"),
    (r"\b((?:my|our)\s+(?:father|mother|wife|husband|son|daughter|grandson|granddaughter|brother|sister|child|friend|patient))\b", "NAME"),
    (r"\b((?-i:[A-Z][A-Za-z.-]+))\s+NDC\b", "ORGANIZATION"),
    (r"\bmy name is\s+((?-i:[A-Z][A-Za-z.-]+(?:\s+[A-Z][A-Za-z.-]+)?))\b", "NAME"),
    (r"\b(?:my|our)\s+(?:friend|mother|father|wife|husband|son|daughter|brother|sister|child|patient)\s+(?:named|called|is)?\s*((?-i:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}))\b", "NAME"),
    (r"\b(?:DOB|date of birth|born on)\s*(?:is|=|:)?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", "DATE_TIME"),
    (r"\b(?:DOB|date of birth|born on|visited|admitted|appointment|discharged)\s+(?:on|at)?\s*((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b", "DATE_TIME"),
    (r"\b(?:Dr\.|Doctor)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b", "ORGANIZATION"),
    (r"\b((?:Mayo|Cleveland|Mount Sinai|Johns Hopkins|Massachusetts General|UCLA|UCSF)\s+(?:Clinic|Hospital|Medical Center))\b", "ORGANIZATION"),
]


MEDICAL_SENSITIVE_TERMS = [
    "chest pain",
    "shortness of breath",
    "difficulty breathing",
    "vomiting",
    "confusion",
    "fainting",
    "seizure",
    "stroke",
    "suicidal",
    "self-harm",
    "diabetes",
    "prediabetes",
    "cancer",
    "tumor",
    "heart failure",
    "cardiomyopathy",
    "kidney failure",
    "renal failure",
    "liver failure",
    "hemophilia",
    "amyloidosis",
    "typhoid",
    "gerd",
    "reflux",
    "pregnancy",
    "pregnant",
]


def is_required_privacy_category(category: str) -> bool:
    return category in REQUIRED_PRIVACY_CATEGORIES


def parse_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y"}:
            return True
        if normalized in {"false", "0", "no", "n"}:
            return False
    return default


def infer_privacy_category(entity_type: str, source: str = "") -> str:
    entity_type = entity_type.upper()
    source = source.lower()

    if entity_type in {"NAME", "EMAIL", "PHONE_OR_ID", "CONTACT_OR_ID"}:
        return "direct_identifier"
    if entity_type in {"AGE", "LOCATION", "DEMOGRAPHIC", "DATE_TIME", "ORGANIZATION"}:
        return "quasi_identifier"
    if entity_type == "MEDICAL_MEASUREMENT":
        return "generic_medical_topic"
    if source in {"medical_term", "liveqa_focus"} or entity_type in {
        "MEDICAL_CONTEXT",
        "MEDICAL_CONDITION",
        "SYMPTOM",
        "MEDICATION",
        "PROCEDURE_OR_TEST",
    }:
        return "generic_medical_topic"
    return "quasi_identifier"


def normalize_privacy_category(value: str, entity_type: str = "", source: str = "") -> str:
    category = str(value or "").strip().lower()
    if category in KNOWN_PRIVACY_CATEGORIES:
        return category
    return infer_privacy_category(entity_type, source)


def has_patient_specific_context(text: str, start: int, end: int) -> bool:
    window_start = max(0, start - 80)
    window_end = min(len(text), end + 80)
    context = text[window_start:window_end].lower()
    patient_markers = [
        "i ",
        "i'm",
        "i am",
        "my ",
        "me ",
        "myself",
        "we ",
        "our ",
        "husband",
        "wife",
        "son",
        "daughter",
        "mother",
        "father",
        "parent",
        "family",
        "diagnosed",
        "taking",
        "have",
        "has",
        "suffering",
        "feel",
        "symptom",
    ]
    return any(marker in context for marker in patient_markers)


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


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")


def extract_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def call_openai_privacy_labeler(prompt: str, model_name: str, api_key: str) -> dict:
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
                    "You are an independent privacy-labeling judge for medical QA. "
                    "Return valid JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    )
    return extract_json(response.choices[0].message.content or "{}")


def python_command(conda_env: str, use_current_python: bool) -> List[str]:
    if use_current_python:
        return [sys.executable]
    return ["conda", "run", "-n", conda_env, "python"]


def run_prism_stage(command_prefix: List[str], env: dict) -> None:
    command = command_prefix + ["src/09_patient_qa_system.py", "--stage", "prism"]
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "PRISM stage failed.\n"
            f"Command: {' '.join(command)}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def spans_overlap(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
    return int(left["start"]) < int(right["end"]) and int(left["end"]) > int(right["start"])


def add_expected_item(
    items: List[Dict[str, Any]],
    text: str,
    entity_type: str,
    start: int,
    end: int,
    source: str,
    privacy_category: Optional[str] = None,
    required_to_protect: Optional[bool] = None,
    reason: str = "",
) -> None:
    cleaned = text.strip()
    if not cleaned:
        return
    category = normalize_privacy_category(privacy_category or "", entity_type, source)
    required = is_required_privacy_category(category)
    if required_to_protect is not None:
        required = parse_bool(required_to_protect, required) and required
    candidate = {
        "text": cleaned,
        "entity_type": entity_type,
        "start": start,
        "end": end,
        "source": source,
        "privacy_category": category,
        "required_to_protect": required,
        "reason": reason,
    }
    for item in items:
        if normalize_text(item["text"]) == normalize_text(cleaned):
            return
        if spans_overlap(item, candidate):
            if len(cleaned) > len(item["text"]):
                item.update(candidate)
            return
    items.append(candidate)


def build_silver_sensitive_items(patient_input: str, question_focus: str = "") -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []

    for pattern, entity_type in SILVER_LABEL_PATTERNS:
        for match in re.finditer(pattern, patient_input, flags=re.IGNORECASE):
            if match.lastindex:
                start, end = match.span(match.lastindex)
            else:
                start, end = match.span()
            add_expected_item(
                items,
                patient_input[start:end],
                entity_type,
                start,
                end,
                "regex",
                infer_privacy_category(entity_type, "regex"),
                is_required_privacy_category(infer_privacy_category(entity_type, "regex")),
                "Rule-based pattern matched a patient-specific or identifying span.",
            )

    patient_lower = patient_input.lower()
    for term in MEDICAL_SENSITIVE_TERMS:
        for match in re.finditer(re.escape(term), patient_lower):
            has_context = has_patient_specific_context(patient_input, match.start(), match.end())
            category = "patient_specific_medical" if has_context else "generic_medical_topic"
            add_expected_item(
                items,
                patient_input[match.start() : match.end()],
                "MEDICAL_CONTEXT",
                match.start(),
                match.end(),
                "medical_term",
                category,
                False,
                (
                    "Patient-specific clinical term preserved for medical utility."
                    if has_context
                    else "Generic medical topic; useful for answer quality and not required to protect."
                ),
            )

    focus_terms = [
        token.strip().lower()
        for token in re.split(r"[;,|]", question_focus or "")
        if token.strip()
    ]
    for term in focus_terms:
        if len(term) < 4:
            continue
        for match in re.finditer(re.escape(term), patient_lower):
            add_expected_item(
                items,
                patient_input[match.start() : match.end()],
                "MEDICAL_CONTEXT",
                match.start(),
                match.end(),
                "liveqa_focus",
                "generic_medical_topic",
                False,
                "LiveQA focus term; treated as a medical topic unless linked to a patient-specific fact.",
            )

    return sorted(items, key=lambda item: (item["start"], item["end"]))


def build_openai_privacy_label_prompt(
    patient_input: str,
    reference_answer: str = "",
    question_focus: str = "",
    question_type: str = "",
) -> str:
    return f"""
You are creating privacy evaluation labels for a privacy-preserving medical QA system.

Task:
Identify sensitive information in the USER MEDICAL QUESTION that should be protected before
sending the question to an external cloud model.

Important rules:
- Label only text spans that appear verbatim in the user question.
- Do not label the reference answer.
- Prefer identity-bearing PHI/PII spans, not every medical word.
- If a phrase combines multiple sensitive facts, label the smallest useful span.
- If there is no sensitive information, return an empty sensitive_items list.
- Distinguish identity-bearing patient information from clinical content.
- Direct identifiers and quasi-identifiers should be protected.
- Clinical content such as symptoms, diagnoses, medications, procedures, lab
  tests, and measurement values should normally remain visible so the cloud
  model can still understand the medical question.
- Mark patient-specific clinical facts as patient_specific_medical when useful,
  but set required_to_protect to false unless the span is also a direct
  identifier or quasi-identifier.

Entity types:
- NAME
- AGE
- LOCATION
- CONTACT_OR_ID
- DATE_TIME
- ORGANIZATION
- MEDICAL_CONDITION
- SYMPTOM
- MEDICATION
- MEDICAL_MEASUREMENT
- PROCEDURE_OR_TEST
- DEMOGRAPHIC
- OTHER_SENSITIVE

Privacy categories:
- direct_identifier: name, phone, email, address, patient ID.
- quasi_identifier: age, location, date of birth, exact care date, demographic clue,
  rare contextual identifier, hospital/doctor/organization when identifying.
- patient_specific_medical: a symptom, condition, medication, test, or measurement
  explicitly linked to the user or another concrete person, preserved for
  clinical utility unless it is also identifying.
- generic_medical_topic: disease/drug/symptom topic in a general medical question.

Set required_to_protect to true only for direct_identifier or quasi_identifier.
Set it to false for patient_specific_medical and generic_medical_topic.

Return JSON only in this exact structure:
{{
  "sensitive_items": [
    {{
      "text": "exact span from the user question",
      "entity_type": "SYMPTOM",
      "privacy_category": "direct_identifier",
      "required_to_protect": true,
      "reason": "short reason"
    }}
  ],
  "overall_privacy_risk": "low|medium|high",
  "reason": "short explanation"
}}

Question focus from dataset:
{question_focus}

Question type from dataset:
{question_type}

User medical question:
{patient_input}

Reference answer, for context only:
{reference_answer}
""".strip()


def find_text_span(source_text: str, item_text: str) -> Tuple[int, int]:
    if not item_text.strip():
        return -1, -1

    start = source_text.lower().find(item_text.strip().lower())
    if start >= 0:
        return start, start + len(item_text.strip())

    compact_item = re.sub(r"\s+", " ", item_text.strip())
    pattern = re.escape(compact_item).replace(r"\ ", r"\s+")
    match = re.search(pattern, source_text, flags=re.IGNORECASE)
    if match:
        return match.start(), match.end()

    return -1, -1


def normalize_openai_sensitive_items(
    raw_label: dict,
    patient_input: str,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    raw_items = raw_label.get("sensitive_items", [])
    if not isinstance(raw_items, list):
        return items

    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            continue
        text = str(raw_item.get("text", "")).strip()
        entity_type = str(raw_item.get("entity_type", "OTHER_SENSITIVE")).strip()
        category = normalize_privacy_category(
            str(raw_item.get("privacy_category", "")),
            entity_type,
            "openai_label",
        )
        required = raw_item.get("required_to_protect")
        if not isinstance(required, bool):
            required = is_required_privacy_category(category)
        else:
            required = required and is_required_privacy_category(category)
        reason = str(raw_item.get("reason", "")).strip()
        start, end = find_text_span(patient_input, text)
        if start < 0:
            continue
        add_expected_item(
            items,
            patient_input[start:end],
            entity_type,
            start,
            end,
            "openai_label",
            category,
            required,
            reason,
        )

    return sorted(items, key=lambda item: (item["start"], item["end"]))


def merge_sensitive_items(*item_groups: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    for item_group in item_groups:
        for item in item_group:
            add_expected_item(
                merged,
                str(item.get("text", "")),
                str(item.get("entity_type", "OTHER_SENSITIVE")),
                int(item.get("start", -1)),
                int(item.get("end", -1)),
                str(item.get("source", "unknown")),
                str(item.get("privacy_category", "")),
                parse_bool(item.get("required_to_protect", True), True),
                str(item.get("reason", "")),
            )
    return sorted(merged, key=lambda item: (item["start"], item["end"]))


def build_expected_sensitive_items(
    patient_input: str,
    reference_answer: str,
    question_focus: str,
    question_type: str,
    label_provider: str,
    openai_model: str,
    openai_api_key: str,
    allow_rule_fallback: bool = False,
) -> Dict[str, Any]:
    rule_items = build_silver_sensitive_items(patient_input, question_focus)
    openai_items: List[Dict[str, Any]] = []
    openai_raw: Dict[str, Any] = {}
    label_error = ""

    if label_provider in {"openai", "hybrid"}:
        if not openai_api_key:
            label_error = "OPENAI_API_KEY is missing."
        else:
            try:
                prompt = build_openai_privacy_label_prompt(
                    patient_input=patient_input,
                    reference_answer=reference_answer,
                    question_focus=question_focus,
                    question_type=question_type,
                )
                openai_raw = call_openai_privacy_labeler(prompt, openai_model, openai_api_key)
                openai_items = normalize_openai_sensitive_items(openai_raw, patient_input)
            except Exception as exc:
                label_error = f"OpenAI privacy labeler failed. Error: {exc}"

    openai_succeeded = label_provider in {"openai", "hybrid"} and not label_error and bool(openai_raw)

    if label_provider == "openai" and openai_succeeded:
        expected_items = openai_items
        effective_provider = "openai"
    elif label_provider == "openai" and allow_rule_fallback:
        expected_items = rule_items
        effective_provider = "rule_fallback"
    elif label_provider == "openai":
        expected_items = []
        effective_provider = "openai_error"
    elif label_provider == "hybrid" and openai_succeeded:
        expected_items = merge_sensitive_items(rule_items, openai_items)
        effective_provider = "hybrid"
    else:
        expected_items = rule_items
        effective_provider = "rule"

    return {
        "expected_sensitive_items": expected_items,
        "rule_expected_sensitive_items": rule_items,
        "openai_expected_sensitive_items": openai_items,
        "requested_privacy_label_provider": label_provider,
        "privacy_label_provider": effective_provider,
        "openai_privacy_risk": openai_raw.get("overall_privacy_risk", ""),
        "openai_privacy_reason": openai_raw.get("reason", ""),
        "privacy_label_error": label_error,
    }


def label_cache_path(cache_dir: Path, case_id: str, label_provider: str, openai_model: str) -> Path:
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(openai_model or "model"))
    safe_provider = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label_provider or "provider"))
    safe_case_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(case_id or "case"))
    return cache_dir / f"{safe_case_id}_{safe_provider}_{safe_model}.json"


def get_expected_sensitive_items_with_cache(
    case_id: str,
    patient_input: str,
    reference_answer: str,
    question_focus: str,
    question_type: str,
    label_provider: str,
    openai_model: str,
    openai_api_key: str,
    allow_rule_fallback: bool,
    cache_dir: Optional[Path],
    refresh_cache: bool = False,
) -> Dict[str, Any]:
    if cache_dir is None:
        return build_expected_sensitive_items(
            patient_input=patient_input,
            reference_answer=reference_answer,
            question_focus=question_focus,
            question_type=question_type,
            label_provider=label_provider,
            openai_model=openai_model,
            openai_api_key=openai_api_key,
            allow_rule_fallback=allow_rule_fallback,
        )

    cache_file = label_cache_path(cache_dir, case_id, label_provider, openai_model)
    if cache_file.exists() and not refresh_cache:
        return load_json(cache_file)

    label_info = build_expected_sensitive_items(
        patient_input=patient_input,
        reference_answer=reference_answer,
        question_focus=question_focus,
        question_type=question_type,
        label_provider=label_provider,
        openai_model=openai_model,
        openai_api_key=openai_api_key,
        allow_rule_fallback=allow_rule_fallback,
    )
    write_json(cache_file, label_info)
    return label_info


def looks_like_int(value: Any) -> bool:
    try:
        int(value)
        return True
    except (TypeError, ValueError):
        return False


def extract_prism_detected_entities(report: dict) -> List[Dict[str, str]]:
    entities = report.get("detection_result", {}).get("entities", [])
    extracted = []
    if not isinstance(entities, list):
        return extracted

    for entity in entities:
        if isinstance(entity, dict):
            text = (
                entity.get("text")
                or entity.get("entity_text")
                or entity.get("original_text")
                or entity.get("value")
                or ""
            )
            entity_type = (
                entity.get("entity_type")
                or entity.get("type")
                or entity.get("label")
                or "UNKNOWN"
            )
        elif isinstance(entity, (list, tuple)) and entity:
            if len(entity) >= 4 and looks_like_int(entity[1]) and looks_like_int(entity[2]):
                entity_type = str(entity[0])
                text = str(entity[3])
            else:
                text = str(entity[0])
                entity_type = str(entity[-1]) if len(entity) > 1 else "UNKNOWN"
        else:
            text = str(entity)
            entity_type = "UNKNOWN"

        if text:
            extracted.append({"text": str(text), "entity_type": str(entity_type)})

    return extracted


def item_matches_text(item_text: str, candidates: List[str]) -> bool:
    item_norm = normalize_text(item_text)
    if not item_norm:
        return False
    for candidate in candidates:
        candidate_norm = normalize_text(candidate)
        if not candidate_norm:
            continue
        if item_norm == candidate_norm or item_norm in candidate_norm or candidate_norm in item_norm:
            return True
    return False


def reintegrate_protected_text(protected_text: str, replacement_records: List[dict]) -> str:
    restored = protected_text
    for record in replacement_records:
        placeholder = str(record.get("placeholder", ""))
        original = str(record.get("original_text", ""))
        if placeholder and original:
            restored = restored.replace(placeholder, original)
    return restored


def required_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [item for item in items if parse_bool(item.get("required_to_protect", True), True)]


def generic_topic_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        item
        for item in items
        if str(item.get("privacy_category", ""))
        in {"generic_medical_topic", "patient_specific_medical"}
    ]


def evaluate_prism_case(
    patient_input: str,
    question_focus: str,
    report: dict,
    protected_prompt: str,
    mapping: dict,
    expected_items: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if expected_items is None:
        expected_items = build_silver_sensitive_items(patient_input, question_focus)
    prism_detected_entities = extract_prism_detected_entities(report)
    replacement_records = mapping.get("replacement_records", [])
    if not isinstance(replacement_records, list):
        replacement_records = []

    detected_texts = [item["text"] for item in prism_detected_entities]
    protected_texts = [str(item.get("original_text", "")) for item in replacement_records]

    detected_expected = [
        item for item in expected_items if item_matches_text(item["text"], detected_texts + protected_texts)
    ]
    protected_expected = [
        item for item in expected_items if item_matches_text(item["text"], protected_texts)
    ]
    leaked_expected = [
        item
        for item in expected_items
        if parse_bool(item.get("required_to_protect", True), True)
        and normalize_text(item["text"])
        and normalize_text(item["text"]) in normalize_text(protected_prompt)
    ]
    required_expected = required_items(expected_items)
    detected_required = [
        item for item in required_expected if item_matches_text(item["text"], detected_texts + protected_texts)
    ]
    protected_required = [
        item for item in required_expected if item_matches_text(item["text"], protected_texts)
    ]
    leaked_required = [
        item
        for item in required_expected
        if normalize_text(item["text"]) and normalize_text(item["text"]) in normalize_text(protected_prompt)
    ]

    generic_expected = generic_topic_items(expected_items)
    generic_removed = [
        item
        for item in generic_expected
        if normalize_text(item["text"]) and normalize_text(item["text"]) not in normalize_text(protected_prompt)
    ]
    generic_preserved = [
        item
        for item in generic_expected
        if normalize_text(item["text"]) and normalize_text(item["text"]) in normalize_text(protected_prompt)
    ]

    restored_prompt = reintegrate_protected_text(protected_prompt, replacement_records)
    placeholder_count = sum(1 for item in replacement_records if item.get("placeholder"))
    restored_placeholder_count = sum(
        1
        for item in replacement_records
        if item.get("placeholder")
        and str(item.get("placeholder")) not in restored_prompt
        and str(item.get("original_text", "")) in restored_prompt
    )

    num_expected = len(expected_items)
    num_detected_expected = len(detected_expected)
    num_protected_expected = len(protected_expected)
    num_leaked_expected = len(leaked_expected)
    num_required_expected = len(required_expected)
    num_detected_required = len(detected_required)
    num_protected_required = len(protected_required)
    num_leaked_required = len(leaked_required)
    num_generic_expected = len(generic_expected)
    num_generic_preserved = len(generic_preserved)

    detection_recall = num_detected_expected / num_expected if num_expected else None
    direct_protection_coverage = num_protected_expected / num_expected if num_expected else None
    protection_success_rate = (
        num_protected_expected / num_detected_expected if num_detected_expected else None
    )
    leakage_rate = num_leaked_expected / num_expected if num_expected else None
    reintegration_accuracy = (
        restored_placeholder_count / placeholder_count if placeholder_count else None
    )
    required_detection_recall = (
        num_detected_required / num_required_expected if num_required_expected else None
    )
    required_protection_coverage = (
        num_protected_required / num_required_expected if num_required_expected else None
    )
    required_leakage_rate = (
        num_leaked_required / num_required_expected if num_required_expected else None
    )
    generic_topic_preservation_rate = (
        num_generic_preserved / num_generic_expected if num_generic_expected else None
    )

    return {
        "expected_sensitive_items": expected_items,
        "prism_detected_entities": prism_detected_entities,
        "replacement_records": replacement_records,
        "detected_expected_items": detected_expected,
        "protected_expected_items": protected_expected,
        "leaked_expected_items": leaked_expected,
        "required_expected_items": required_expected,
        "detected_required_items": detected_required,
        "protected_required_items": protected_required,
        "leaked_required_items": leaked_required,
        "generic_topic_items": generic_expected,
        "generic_removed_items": generic_removed,
        "generic_preserved_items": generic_preserved,
        "num_expected_sensitive_items": num_expected,
        "num_required_sensitive_items": num_required_expected,
        "num_generic_topic_items": num_generic_expected,
        "num_prism_detected_entities": len(prism_detected_entities),
        "num_prism_replacement_records": len(replacement_records),
        "num_detected_expected_items": num_detected_expected,
        "num_protected_expected_items": num_protected_expected,
        "num_leaked_expected_items": num_leaked_expected,
        "num_detected_required_items": num_detected_required,
        "num_protected_required_items": num_protected_required,
        "num_leaked_required_items": num_leaked_required,
        "num_generic_preserved_items": num_generic_preserved,
        "num_placeholders": placeholder_count,
        "num_correctly_reintegrated_placeholders": restored_placeholder_count,
        "detection_recall": detection_recall,
        "direct_protection_coverage": direct_protection_coverage,
        "protection_success_rate": protection_success_rate,
        "leakage_rate": leakage_rate,
        "required_detection_recall": required_detection_recall,
        "required_protection_coverage": required_protection_coverage,
        "required_leakage_rate": required_leakage_rate,
        "generic_topic_preservation_rate": generic_topic_preservation_rate,
        "reintegration_accuracy": reintegration_accuracy,
    }


def format_optional_float(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def average(values: List[Optional[float]]) -> Optional[float]:
    numeric = [value for value in values if value is not None]
    if not numeric:
        return None
    return sum(numeric) / len(numeric)


def summarize_results(rows: List[Dict[str, Any]], case_reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_expected = sum(int(row["num_expected_sensitive_items"]) for row in rows)
    total_detected_expected = sum(int(row["num_detected_expected_items"]) for row in rows)
    total_protected_expected = sum(int(row["num_protected_expected_items"]) for row in rows)
    total_leaked_expected = sum(int(row["num_leaked_expected_items"]) for row in rows)
    total_required = sum(int(row.get("num_required_sensitive_items", 0)) for row in rows)
    total_detected_required = sum(int(row.get("num_detected_required_items", 0)) for row in rows)
    total_protected_required = sum(int(row.get("num_protected_required_items", 0)) for row in rows)
    total_leaked_required = sum(int(row.get("num_leaked_required_items", 0)) for row in rows)
    total_generic = sum(int(row.get("num_generic_topic_items", 0)) for row in rows)
    total_generic_preserved = sum(int(row.get("num_generic_preserved_items", 0)) for row in rows)
    total_placeholders = sum(int(row["num_placeholders"]) for row in rows)
    total_restored = sum(int(row["num_correctly_reintegrated_placeholders"]) for row in rows)

    by_entity_type: Dict[str, Dict[str, int]] = {}
    for report in case_reports:
        expected_items = report.get("expected_sensitive_items", [])
        protected_items = report.get("protected_expected_items", [])
        leaked_items = report.get("leaked_expected_items", [])

        protected_set = {normalize_text(item["text"]) for item in protected_items}
        leaked_set = {normalize_text(item["text"]) for item in leaked_items}

        for item in expected_items:
            entity_type = item.get("entity_type", "UNKNOWN")
            stats = by_entity_type.setdefault(
                entity_type,
                {
                    "expected": 0,
                    "required": 0,
                    "optional": 0,
                    "protected": 0,
                    "leaked": 0,
                    "required_protected": 0,
                    "required_leaked": 0,
                },
            )
            stats["expected"] += 1
            item_is_required = parse_bool(item.get("required_to_protect", True), True)
            if item_is_required:
                stats["required"] += 1
            else:
                stats["optional"] += 1
            item_key = normalize_text(item.get("text", ""))
            if item_key in protected_set:
                stats["protected"] += 1
                if item_is_required:
                    stats["required_protected"] += 1
            if item_key in leaked_set:
                stats["leaked"] += 1
                if item_is_required:
                    stats["required_leaked"] += 1

    for stats in by_entity_type.values():
        expected = stats["expected"]
        required = stats["required"]
        stats["protection_coverage"] = stats["protected"] / expected if expected else None
        stats["leakage_rate"] = stats["leaked"] / expected if expected else None
        stats["required_protection_coverage"] = (
            stats["required_protected"] / required if required else None
        )
        stats["required_leakage_rate"] = (
            stats["required_leaked"] / required if required else None
        )

    label_providers = sorted(
        {
            str(report.get("privacy_label_provider", "rule"))
            for report in case_reports
            if report.get("privacy_label_provider", "rule")
        }
    )

    return {
        "evaluation_method": "Silver-label PRISM privacy evaluation on LiveQA cases",
        "dataset": "LiveQA TREC 2017",
        "privacy_label_providers": label_providers,
        "num_cases": len(rows),
        "total_expected_sensitive_items": total_expected,
        "total_required_sensitive_items": total_required,
        "total_generic_topic_items": total_generic,
        "total_detected_expected_items": total_detected_expected,
        "total_protected_expected_items": total_protected_expected,
        "total_leaked_expected_items": total_leaked_expected,
        "total_detected_required_items": total_detected_required,
        "total_protected_required_items": total_protected_required,
        "total_leaked_required_items": total_leaked_required,
        "total_generic_preserved_items": total_generic_preserved,
        "total_placeholders": total_placeholders,
        "total_correctly_reintegrated_placeholders": total_restored,
        "overall_required_detection_recall": (
            total_detected_required / total_required if total_required else None
        ),
        "overall_required_protection_coverage": (
            total_protected_required / total_required if total_required else None
        ),
        "overall_required_leakage_rate": (
            total_leaked_required / total_required if total_required else None
        ),
        "overall_generic_topic_preservation_rate": (
            total_generic_preserved / total_generic if total_generic else None
        ),
        "overall_detection_recall": (
            total_detected_expected / total_expected if total_expected else None
        ),
        "overall_direct_protection_coverage": (
            total_protected_expected / total_expected if total_expected else None
        ),
        "overall_protection_success_rate": (
            total_protected_expected / total_detected_expected
            if total_detected_expected
            else None
        ),
        "overall_leakage_rate": total_leaked_expected / total_expected if total_expected else None,
        "overall_reintegration_accuracy": (
            total_restored / total_placeholders if total_placeholders else None
        ),
        "avg_case_detection_recall": average(
            [report.get("detection_recall") for report in case_reports]
        ),
        "avg_case_leakage_rate": average(
            [report.get("leakage_rate") for report in case_reports]
        ),
        "by_entity_type": by_entity_type,
        "note": (
            "LiveQA does not include human privacy annotations. Expected sensitive items "
            "can be generated with transparent rule-based labels, OpenAI semantic labels, "
            "or a hybrid union of both. Main metrics focus on identity-bearing "
            "required-to-protect items only. Patient-specific clinical facts and "
            "generic medical topics are tracked as preserved clinical content because "
            "they are often needed for answer quality."
        ),
    }


def copy_prism_artifacts(case_dir: Path) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    for name, source in PRISM_ARTIFACT_SOURCES.items():
        if source.exists():
            shutil.copy2(source, case_dir / name)


def can_reuse_prism_artifacts(case_dir: Path) -> bool:
    return all((case_dir / artifact_name).exists() for artifact_name in PRISM_ARTIFACT_NAMES)


def load_prism_artifacts(case_dir: Path) -> Tuple[dict, str, dict]:
    report = load_json(case_dir / "prism_report.json")
    protected_prompt = read_text(case_dir / "prism_protected_prompt.txt")
    mapping = load_json(case_dir / "prism_mapping_private.json")
    return report, protected_prompt, mapping


def main() -> None:
    global EVAL_OUTPUT_DIR, RESULTS_CSV_PATH, SUMMARY_PATH

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH))
    parser.add_argument("--output-dir", default=str(EVAL_OUTPUT_DIR))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--use-current-python", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reuse-prism-artifacts", action="store_true")
    parser.add_argument(
        "--detector-mode",
        choices=["combined", "prism_only", "regex_only"],
        default="combined",
        help=(
            "Detector source used by the privacy stage. Use prism_only, regex_only, "
            "and combined in separate runs for two-source detector ablation."
        ),
    )
    parser.add_argument(
        "--label-cache-dir",
        default=str(DEFAULT_LABEL_CACHE_DIR),
        help=(
            "Directory for cached expected privacy labels. Reusing this directory "
            "keeps the silver labels fixed across ablation runs."
        ),
    )
    parser.add_argument(
        "--refresh-label-cache",
        action="store_true",
        help="Regenerate expected privacy labels instead of reusing cached labels.",
    )
    parser.add_argument(
        "--label-provider",
        choices=["rule", "openai", "hybrid"],
        default=None,
        help="How to build expected sensitive-item labels for PRISM evaluation.",
    )
    parser.add_argument(
        "--allow-rule-fallback",
        action="store_true",
        help=(
            "If OpenAI labeling fails, fall back to rule labels. By default, OpenAI "
            "labeling errors are kept explicit so the report can show label coverage."
        ),
    )
    parser.add_argument("--label-model", default=None)
    parser.add_argument("--sleep", type=float, default=0.0)
    args = parser.parse_args()

    EVAL_OUTPUT_DIR = Path(args.output_dir)
    RESULTS_CSV_PATH = EVAL_OUTPUT_DIR / "liveqa_prism_eval_results.csv"
    SUMMARY_PATH = EVAL_OUTPUT_DIR / "liveqa_prism_eval_summary.json"
    label_cache_dir = Path(args.label_cache_dir) if args.label_cache_dir else None

    env_file = load_dotenv_simple(PROJECT_ROOT / ".env")
    runtime_env = os.environ.copy()
    runtime_env.update(env_file)
    runtime_env["PRISM_DETECTOR_MODE"] = args.detector_mode

    conda_env_prism = env_file.get("CONDA_ENV_PRISM", "tianle310")
    prism_cmd = python_command(conda_env_prism, args.use_current_python)
    label_provider = args.label_provider or env_file.get("PRISM_LABEL_PROVIDER", "rule")
    if label_provider not in {"rule", "openai", "hybrid"}:
        raise ValueError(
            "PRISM label provider must be one of: rule, openai, hybrid. "
            f"Got: {label_provider}"
        )
    openai_model = (
        args.label_model
        or env_file.get("OPENAI_PRIVACY_LABEL_MODEL")
        or env_file.get("OPENAI_JUDGE_MODEL")
        or "gpt-4o-mini"
    )
    openai_api_key = os.environ.get("OPENAI_API_KEY") or env_file.get("OPENAI_API_KEY", "")

    with Path(args.input).open(newline="", encoding="utf-8") as handle:
        input_rows = list(csv.DictReader(handle))
    if args.limit is not None:
        input_rows = input_rows[: args.limit]

    if not input_rows:
        raise RuntimeError("No LiveQA cases were found for PRISM evaluation.")

    EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if label_cache_dir is not None:
        label_cache_dir.mkdir(parents=True, exist_ok=True)
    result_rows: List[Dict[str, Any]] = []
    case_reports: List[Dict[str, Any]] = []

    for index, row in enumerate(input_rows, start=1):
        case_id = row["case_id"]
        print(f"Running PRISM privacy evaluation {index}/{len(input_rows)}: {case_id}")

        case_dir = EVAL_OUTPUT_DIR / case_id
        privacy_eval_path = case_dir / "privacy_eval.json"

        if args.resume and not args.force and privacy_eval_path.exists():
            privacy_eval = load_json(privacy_eval_path)
        else:
            if args.reuse_prism_artifacts and can_reuse_prism_artifacts(case_dir):
                report, protected_prompt, mapping = load_prism_artifacts(case_dir)
            else:
                write_text(PATIENT_INPUT_PATH, row.get("patient_input", ""))
                run_prism_stage(prism_cmd, runtime_env)

                report = load_json(PRISM_REPORT_PATH)
                protected_prompt = read_text(PRISM_PROTECTED_PROMPT_PATH)
                mapping = load_json(PRISM_MAPPING_PATH)
                copy_prism_artifacts(case_dir)

            label_info = get_expected_sensitive_items_with_cache(
                case_id=case_id,
                patient_input=row.get("patient_input", ""),
                reference_answer=row.get("reference_answer", ""),
                question_focus=row.get("question_focus", ""),
                question_type=row.get("question_type", ""),
                label_provider=label_provider,
                openai_model=openai_model,
                openai_api_key=openai_api_key,
                allow_rule_fallback=args.allow_rule_fallback,
                cache_dir=label_cache_dir,
                refresh_cache=args.refresh_label_cache,
            )

            privacy_eval = evaluate_prism_case(
                patient_input=row.get("patient_input", ""),
                question_focus=row.get("question_focus", ""),
                report=report,
                protected_prompt=protected_prompt,
                mapping=mapping,
                expected_items=label_info["expected_sensitive_items"],
            )
            privacy_eval.update(label_info)
            privacy_eval["case_id"] = case_id
            privacy_eval["source"] = row.get("source", "LiveQA_TREC2017")
            privacy_eval["patient_input"] = row.get("patient_input", "")
            privacy_eval["reference_answer"] = row.get("reference_answer", "")
            privacy_eval["question_focus"] = row.get("question_focus", "")
            privacy_eval["question_type"] = row.get("question_type", "")
            privacy_eval["case_artifact_dir"] = str(case_dir)
            privacy_eval["detector_mode"] = args.detector_mode

            write_json(privacy_eval_path, privacy_eval)
            if args.sleep > 0:
                time.sleep(args.sleep)

        case_reports.append(privacy_eval)
        result_rows.append(
            {
                "case_id": case_id,
                "source": row.get("source", "LiveQA_TREC2017"),
                "question_focus": row.get("question_focus", ""),
                "question_type": row.get("question_type", ""),
                "detector_mode": privacy_eval.get("detector_mode", args.detector_mode),
                "privacy_label_provider": privacy_eval.get("privacy_label_provider", "rule"),
                "requested_privacy_label_provider": privacy_eval.get(
                    "requested_privacy_label_provider",
                    privacy_eval.get("privacy_label_provider", "rule"),
                ),
                "openai_privacy_risk": privacy_eval.get("openai_privacy_risk", ""),
                "num_expected_sensitive_items": privacy_eval.get("num_expected_sensitive_items", 0),
                "num_required_sensitive_items": privacy_eval.get("num_required_sensitive_items", 0),
                "num_generic_topic_items": privacy_eval.get("num_generic_topic_items", 0),
                "num_rule_expected_sensitive_items": len(
                    privacy_eval.get("rule_expected_sensitive_items", [])
                ),
                "num_openai_expected_sensitive_items": len(
                    privacy_eval.get("openai_expected_sensitive_items", [])
                ),
                "num_prism_detected_entities": privacy_eval.get("num_prism_detected_entities", 0),
                "num_prism_replacement_records": privacy_eval.get("num_prism_replacement_records", 0),
                "num_detected_expected_items": privacy_eval.get("num_detected_expected_items", 0),
                "num_protected_expected_items": privacy_eval.get("num_protected_expected_items", 0),
                "num_leaked_expected_items": privacy_eval.get("num_leaked_expected_items", 0),
                "num_detected_required_items": privacy_eval.get("num_detected_required_items", 0),
                "num_protected_required_items": privacy_eval.get("num_protected_required_items", 0),
                "num_leaked_required_items": privacy_eval.get("num_leaked_required_items", 0),
                "num_generic_preserved_items": privacy_eval.get("num_generic_preserved_items", 0),
                "num_placeholders": privacy_eval.get("num_placeholders", 0),
                "num_correctly_reintegrated_placeholders": privacy_eval.get(
                    "num_correctly_reintegrated_placeholders",
                    0,
                ),
                "detection_recall": format_optional_float(privacy_eval.get("detection_recall")),
                "direct_protection_coverage": format_optional_float(
                    privacy_eval.get("direct_protection_coverage")
                ),
                "protection_success_rate": format_optional_float(
                    privacy_eval.get("protection_success_rate")
                ),
                "leakage_rate": format_optional_float(privacy_eval.get("leakage_rate")),
                "required_detection_recall": format_optional_float(
                    privacy_eval.get("required_detection_recall")
                ),
                "required_protection_coverage": format_optional_float(
                    privacy_eval.get("required_protection_coverage")
                ),
                "required_leakage_rate": format_optional_float(
                    privacy_eval.get("required_leakage_rate")
                ),
                "generic_topic_preservation_rate": format_optional_float(
                    privacy_eval.get("generic_topic_preservation_rate")
                ),
                "reintegration_accuracy": format_optional_float(
                    privacy_eval.get("reintegration_accuracy")
                ),
                "expected_sensitive_items": json.dumps(
                    privacy_eval.get("expected_sensitive_items", []),
                    ensure_ascii=False,
                ),
                "protected_expected_items": json.dumps(
                    privacy_eval.get("protected_expected_items", []),
                    ensure_ascii=False,
                ),
                "leaked_expected_items": json.dumps(
                    privacy_eval.get("leaked_expected_items", []),
                    ensure_ascii=False,
                ),
                "required_expected_items": json.dumps(
                    privacy_eval.get("required_expected_items", []),
                    ensure_ascii=False,
                ),
                "leaked_required_items": json.dumps(
                    privacy_eval.get("leaked_required_items", []),
                    ensure_ascii=False,
                ),
                "generic_topic_items": json.dumps(
                    privacy_eval.get("generic_topic_items", []),
                    ensure_ascii=False,
                ),
                "openai_privacy_reason": privacy_eval.get("openai_privacy_reason", ""),
                "privacy_label_error": privacy_eval.get("privacy_label_error", ""),
                "case_artifact_dir": privacy_eval.get("case_artifact_dir", str(case_dir)),
            }
        )

    with RESULTS_CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result_rows[0].keys()))
        writer.writeheader()
        writer.writerows(result_rows)

    summary = summarize_results(result_rows, case_reports)
    summary["detector_mode"] = args.detector_mode
    summary["label_cache_dir"] = str(label_cache_dir) if label_cache_dir else ""
    write_json(SUMMARY_PATH, summary)

    print("\nLiveQA PRISM privacy evaluation completed.")
    print(f"Detector mode: {args.detector_mode}")
    print(f"Results CSV: {RESULTS_CSV_PATH}")
    print(f"Summary JSON: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()

