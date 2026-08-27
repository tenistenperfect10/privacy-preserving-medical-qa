import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv


PROJECT_ROOT = Path(
    os.environ.get(
        "MED_PROJECT_ROOT",
        Path(__file__).resolve().parents[1]
    )
)
YU_ROOT = PROJECT_ROOT.parent
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_PATH)

LOCAL_GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
LOCAL_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
LOCAL_OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "dummy_key")

LOCAL_MEDGEMMA_MODE = os.environ.get("LOCAL_MEDGEMMA_MODE", "real").lower()
CONDA_ENV_MEDGEMMA = os.environ.get("CONDA_ENV_MEDGEMMA", "tianle310")
CONDA_ENV_ROUTELLM = os.environ.get("CONDA_ENV_ROUTELLM", "tianle310")
CONDA_ENV_PRISM = os.environ.get("CONDA_ENV_PRISM", "tianle310")
CONDA_ENV_GEMINI = os.environ.get("CONDA_ENV_GEMINI", "tianle310")

ROUTELLM_DEFAULT_ROUTER = os.environ.get("ROUTELLM_ROUTER", "quality_aware")
ROUTELLM_DEFAULT_THRESHOLD = os.environ.get("ROUTELLM_THRESHOLD", "0.5")
QUALITY_ROUTER_DEFAULT_THRESHOLD = os.environ.get("QUALITY_ROUTER_THRESHOLD", "10")

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

PATIENT_INPUT_PATH = OUTPUT_DIR / "current_patient_input.txt"
LOCAL_ANSWER_PATH = OUTPUT_DIR / "local_patient_answer.txt"
LOCAL_PROMPT_PATH = OUTPUT_DIR / "local_patient_prompt.txt"

ROUTING_PATH = OUTPUT_DIR / "routellm_patient_routing.json"
ROUTING_PROMPT_PATH = OUTPUT_DIR / "routellm_patient_prompt.txt"

PRISM_REPORT_PATH = OUTPUT_DIR / "prism_patient_report.json"
PRISM_PROTECTED_PROMPT_PATH = OUTPUT_DIR / "prism_protected_patient_prompt.txt"
PRISM_MAPPING_PATH = OUTPUT_DIR / "prism_patient_mapping_private.json"

CLOUD_RESPONSE_PATH = OUTPUT_DIR / "gemini_cloud_response.txt"
GEMINI_EXTERNAL_PROMPT_PATH = OUTPUT_DIR / "gemini_external_prompt.txt"

FINAL_ANSWER_PATH = OUTPUT_DIR / "final_patient_answer.txt"
FINAL_REPORT_PATH = OUTPUT_DIR / "final_patient_report.json"
SYSTEM_EVALUATION_REPORT_PATH = OUTPUT_DIR / "system_evaluation_report.json"
QA_LOG_PATH = OUTPUT_DIR / "patient_qa_log.json"


def load_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return path.read_text(encoding="utf-8")


def write_text(path: Path, text: str):
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict):
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        json.dumps(data, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )


def run_command(command, step_name: str, env=None):
    print("\n" + "=" * 80)
    print(f"Running step: {step_name}")
    print("=" * 80)
    print(" ".join(command))
    print("-" * 80)

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        env=env,
    )

    if result.stdout:
        print(result.stdout)

    if result.stderr:
        print("STDERR:")
        print(result.stderr)

    if result.returncode != 0:
        raise RuntimeError(
            f"Step failed: {step_name}\n"
            f"Return code: {result.returncode}"
        )

    print(f"Step completed: {step_name}")


def append_log(entry: dict):
    logs = []

    if QA_LOG_PATH.exists():
        try:
            logs = json.loads(QA_LOG_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logs = []

    logs.append(entry)
    write_json(QA_LOG_PATH, logs)


# ============================================================
# Stage 1: local MedGemma
# This function is executed inside conda environment: medgemma
# ============================================================

def stage_local_medgemma():
    from transformers import AutoProcessor, AutoModelForImageTextToText
    import torch

    model_id = "google/medgemma-4b-it"

    patient_input = load_text(PATIENT_INPUT_PATH)

    system_prompt = (
        "You are a medical diagnostic support assistant. "
        "You provide cautious, patient-facing medical support based on the user's input. "
        "You must not provide a final clinical diagnosis. "
        "You must not prescribe medication. "
        "You should explain possible medical relevance, possible risk factors, "
        "recommended follow-up checks, and when to consult a healthcare professional."
    )

    user_prompt = f"""
A patient provided the following free-text medical concern:

{patient_input}

Please provide diagnostic support.

Your answer must include:
1. Possible medical relevance of the reported symptoms or indicators.
2. Possible risk factors, if identifiable.
3. Suggested follow-up checks or medical consultation.
4. A clear statement that this is not a clinical diagnosis.
5. No medication prescription.
6. A safety note recommending professional medical evaluation when appropriate.
""".strip()

    write_text(LOCAL_PROMPT_PATH, user_prompt)

    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt}],
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": user_prompt}],
        },
    ]

    print("Loading local MedGemma model...")
    processor = AutoProcessor.from_pretrained(model_id)

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    print("Preparing MedGemma input...")
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device, dtype=torch.bfloat16)

    input_len = inputs["input_ids"].shape[-1]

    print("Generating local diagnostic-support answer...")
    with torch.inference_mode():
        generation = model.generate(
            **inputs,
            max_new_tokens=700,
            do_sample=False,
        )
        generation = generation[0][input_len:]

    answer = processor.decode(generation, skip_special_tokens=True)

    write_text(LOCAL_ANSWER_PATH, answer)

    print("Local MedGemma answer saved to:")
    print(LOCAL_ANSWER_PATH)
    print("\nLocal answer preview:")
    print(answer[:1200])


# ============================================================
# Stage 2: routing decision
# This function is executed inside conda environment: routellm
# ============================================================

def stage_routellm():
    patient_input = load_text(PATIENT_INPUT_PATH)
    local_answer = load_text(LOCAL_ANSWER_PATH)

    routing_prompt = f"""
You are a routing controller for a privacy-preserving medical diagnostic support system.

The system has two model options:

Weak local model:
medgemma-local

Strong external model:
med-gemini-api

Patient free-text input:
{patient_input}

Local MedGemma diagnostic-support answer:
{local_answer}

Routing task:
Decide whether the local MedGemma answer is sufficient, or whether a stronger external medical model is needed.

Prefer the weak local model if:
- the local answer is medically cautious,
- it explains possible relevance and risks,
- it suggests appropriate follow-up checks,
- it does not make a final diagnosis,
- it does not prescribe medication,
- it gives sufficient patient-facing support.

Prefer the strong external model if:
- the case appears complex,
- the local answer is too vague,
- the local answer misses important warning signs,
- the patient input contains multiple symptoms or abnormal measurements,
- stronger medical reasoning may be needed.

Important:
If the strong external model is selected, the original patient input must not be sent directly.
The input must first be processed by PRISM for privacy protection.
""".strip()

    write_text(ROUTING_PROMPT_PATH, routing_prompt)

    #router_name = os.environ.get("ROUTELLM_ROUTER", "mf")
    #random router is used only for pipeline validation and baseline testing in the current prototype
    router_name = os.environ.get("ROUTELLM_ROUTER", ROUTELLM_DEFAULT_ROUTER)

    #threshold = float(os.environ.get("ROUTELLM_THRESHOLD", "0.0")) 
    threshold = float(os.environ.get("ROUTELLM_THRESHOLD", ROUTELLM_DEFAULT_THRESHOLD))

    if router_name in {"quality", "quality_aware", "medical_quality"}:
        from medical_cascade_decision_module import evaluate_local_answer

        quality_threshold = int(
            os.environ.get("QUALITY_ROUTER_THRESHOLD", QUALITY_ROUTER_DEFAULT_THRESHOLD)
        )

        print(
            "Running rule-based quality-aware medical router "
            f"with threshold={quality_threshold}..."
        )

        result = evaluate_local_answer(
            patient_input=patient_input,
            local_answer=local_answer,
            threshold=quality_threshold,
        )

        write_json(ROUTING_PATH, result)

        print("Quality-aware routing completed.")
        print("Routed model:", result["routed_model"])
        print("Decision:", result["decision"])
        print("Total score:", result["total_score"], "/", result["max_score"])
        print("Escalation reasons:", result["escalation_reasons"])
        print("Saved to:", ROUTING_PATH)
        return

    routellm_path = Path(
        os.environ.get(
            "ROUTELLM_PATH",
            PROJECT_ROOT.parent / "RouteLLM"
        )
    )
    sys.path.append(str(routellm_path))

    os.environ["OPENAI_API_KEY"] = LOCAL_OPENAI_API_KEY

    # For random router, no real OpenAI request is needed.
    # Remove Gemini-compatible OpenAI endpoint to avoid embedding-model mismatch.
    os.environ.pop("OPENAI_BASE_URL", None)
    os.environ.pop("OPENAI_API_BASE", None)

    from routellm.controller import Controller

    print(f"Initializing official RouteLLM Controller with router={router_name}...")

    try:
        controller = Controller(
            routers=[router_name],
            strong_model="med-gemini-api",
            weak_model="medgemma-local",
        )

        routed_model = controller.route(
            prompt=routing_prompt,
            router=router_name,
            threshold=threshold,
        )

        fallback_used = False
        error_message = None

    except Exception as e:
        print("Primary RouteLLM router failed.")
        print("Error:", repr(e))
        print("Falling back to official RouteLLM random router for pipeline execution.")

        router_name = "random"
        controller = Controller(
            routers=[router_name],
            strong_model="med-gemini-api",
            weak_model="medgemma-local",
        )

        routed_model = controller.route(
            prompt=routing_prompt,
            router=router_name,
            threshold=threshold,
        )

        fallback_used = True
        error_message = repr(e)

    if routed_model == "medgemma-local":
        decision = "local_only"
        next_step = "return_local_answer"
        explanation = (
            "RouteLLM selected the local MedGemma answer. "
            "The system will directly return the local answer without external transmission."
        )
    else:
        decision = "prism_then_gemini"
        next_step = "run_prism_privacy_stage"
        explanation = (
            "RouteLLM selected the external strong model. "
            "The system must first run PRISM privacy protection before sending anything externally."
        )

    result = {
        "method": "Official RouteLLM Controller.route",
        "router": router_name,
        "threshold": threshold,
        "fallback_used": fallback_used,
        "fallback_error": error_message,
        "weak_model": "medgemma-local",
        "strong_model": "med-gemini-api",
        "routed_model": routed_model,
        "decision": decision,
        "next_step": next_step,
        "explanation": explanation,
    }

    write_json(ROUTING_PATH, result)

    print("RouteLLM routing completed.")
    print("Routed model:", routed_model)
    print("Decision:", decision)
    print("Saved to:", ROUTING_PATH)


# ============================================================
# Stage 3: PRISM privacy stage
# This function is executed inside conda environment: prism310
# ============================================================

def make_json_serializable(obj):
    if isinstance(obj, dict):
        return {key: make_json_serializable(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [make_json_serializable(item) for item in obj]
    if isinstance(obj, tuple):
        return list(obj)
    return obj


def replace_entities_with_obfuscated_values(text: str, protected_entities, obfuscated_values):
    protected_text = text
    records = []

    combined = list(zip(protected_entities, obfuscated_values))
    combined.sort(key=lambda item: item[0][1], reverse=True)

    for entity, obfuscated in combined:
        entity_text, start, end, entity_type = entity

        protected_text = (
            protected_text[:start]
            + str(obfuscated)
            + protected_text[end:]
        )

        records.append(
            {
                "original_text": entity_text,
                "entity_type": entity_type,
                "start": start,
                "end": end,
                "obfuscated_value": str(obfuscated),
            }
        )

    records.reverse()
    return protected_text, records


def build_external_prompt(
    protected_patient_input: str,
    risk_level: str = "not_provided",
) -> str:
    return f"""
You are an external strong medical diagnostic support model.

The patient input below has been de-identified before cloud transmission.
Direct patient-identifying information is hidden or generalized. Clinical
content such as symptoms, diagnoses, medications, tests, and measurement values
is intentionally preserved when it is not directly identifying.

Do not try to reconstruct hidden identities.

Please provide cautious diagnostic support based only on this protected input.

Requirements:
1. Do not claim a final diagnosis.
2. Do not prescribe medication.
3. Explain possible medical relevance and risk factors.
4. Suggest appropriate follow-up checks or medical consultation.
5. State that the answer is not a replacement for professional clinical diagnosis.
6. Treat the coarse risk level as a safety signal, not as a diagnosis.
7. Use the preserved clinical details and coarse risk level when answering;
   do not treat de-identified identity fields as missing medical information.

Coarse patient risk level:
{risk_level}

PRISM-protected patient input:
{protected_patient_input}
""".strip()


def normalize_prism_entity_type(entity_type: str) -> str:
    raw_type = str(entity_type or "").upper()

    if any(key in raw_type for key in ["PERSON", "NAME"]):
        return "NAME"
    if "EMAIL" in raw_type:
        return "EMAIL"
    if any(key in raw_type for key in ["PHONE", "CONTACT", "ACCOUNT"]):
        return "PHONE_OR_ID"
    if raw_type in {"ID", "IDENTIFIER", "ID_NUMBER"} or any(
        key in raw_type for key in ["SSN", "MRN", "RECORD", "INSURANCE", "LICENSE"]
    ):
        return "PHONE_OR_ID"
    if "AGE" in raw_type:
        return "AGE"
    if any(key in raw_type for key in ["LOCATION", "ADDRESS", "CITY", "COUNTRY", "GPE"]):
        return "LOCATION"
    if any(key in raw_type for key in ["DATE", "TIME", "DOB"]):
        return "DATE_TIME"
    if any(key in raw_type for key in ["HOSPITAL", "CLINIC", "ORGANIZATION", "ORG", "DOCTOR", "PROVIDER"]):
        return "ORGANIZATION"
    if any(key in raw_type for key in ["MEDICATION", "DRUG", "SUPPLEMENT"]):
        return "MEDICATION"
    if any(key in raw_type for key in ["DISEASE", "CONDITION", "DIAGNOSIS", "PROBLEM"]):
        return "MEDICAL_CONDITION"
    if "SYMPTOM" in raw_type:
        return "SYMPTOM"
    if any(key in raw_type for key in ["PROCEDURE", "TEST", "LAB"]):
        return "PROCEDURE_OR_TEST"
    if any(key in raw_type for key in ["MEASUREMENT", "GLUCOSE", "BMI", "BLOOD_PRESSURE"]):
        return "MEDICAL_MEASUREMENT"

    return raw_type or "SENSITIVE_ENTITY"


def has_patient_specific_context(text: str, start: int, end: int) -> bool:
    window_start = max(0, start - 90)
    window_end = min(len(text), end + 90)
    window = text[window_start:window_end].lower()

    context_patterns = [
        r"\bi\b",
        r"\bmy\b",
        r"\bme\b",
        r"\bi'm\b",
        r"\bi am\b",
        r"\bwe\b",
        r"\bour\b",
        r"\bpatient\b",
        r"\bfather\b",
        r"\bmother\b",
        r"\bhusband\b",
        r"\bwife\b",
        r"\bson\b",
        r"\bdaughter\b",
        r"\bchild\b",
        r"\bcousin\b",
        r"\bbrother\b",
        r"\bsister\b",
        r"\bdiagnosed\b",
        r"\bsymptoms?\b",
        r"\bfeel\b",
        r"\bfelt\b",
        r"\bsuffering\b",
        r"\btaking\b",
        r"\btake\b",
        r"\bprescribed\b",
        r"\btreatment\b",
        r"\bdose\b",
    ]

    return any(re.search(pattern, window) for pattern in context_patterns)


def trim_entity_span(text: str, start: int, end: int):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    while end > start and text[end - 1] in ".,;:!?)]}":
        end -= 1
    while start < end and text[start] in "([{":
        start += 1
    return start, end, text[start:end]


def add_prism_candidate(candidates, text: str, start: int, end: int, entity_type: str, source: str, priority: int):
    start, end, entity_text = trim_entity_span(text, int(start), int(end))
    if not entity_text:
        return

    candidates.append(
        {
            "text": entity_text,
            "start": start,
            "end": end,
            "type": normalize_prism_entity_type(entity_type),
            "source": source,
            "priority": priority,
        }
    )


def _looks_like_int(value) -> bool:
    try:
        int(value)
        return True
    except (TypeError, ValueError):
        return False


def _is_likely_entity_type(value: str) -> bool:
    normalized = normalize_prism_entity_type(value)
    return normalized in {
        "NAME",
        "EMAIL",
        "PHONE_OR_ID",
        "AGE",
        "LOCATION",
        "DATE_TIME",
        "ORGANIZATION",
        "MEDICATION",
        "MEDICAL_CONDITION",
        "SYMPTOM",
        "PROCEDURE_OR_TEST",
        "MEDICAL_MEASUREMENT",
    } or str(value).upper() in {
        "PERSON",
        "LOCATION",
        "DATE_TIME",
        "ORGANIZATION",
        "GPE",
        "NRP",
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "SSN",
        "MEDICAL_LICENSE",
        "US_PASSPORT",
        "IP_ADDRESS",
        "URL",
    }


def _find_entity_span(patient_input: str, entity_text: str):
    if not entity_text:
        return None, None
    found_start = patient_input.lower().find(str(entity_text).lower())
    if found_start < 0:
        return None, None
    return found_start, found_start + len(str(entity_text))


def _extract_prism_entity_fields(patient_input: str, entity):
    """Return (text, start, end, type) from common PRISM/Presidio formats."""
    entity_text = ""
    start = None
    end = None
    entity_type = ""

    if isinstance(entity, dict):
        start = entity.get("start", entity.get("start_char", entity.get("start_position")))
        end = entity.get("end", entity.get("end_char", entity.get("end_position")))
        entity_text = (
            entity.get("text")
            or entity.get("entity_text")
            or entity.get("original_text")
            or entity.get("value")
            or ""
        )
        entity_type = entity.get("entity_type", entity.get("type", entity.get("label", "")))
    elif isinstance(entity, (list, tuple)):
        if len(entity) >= 4 and _looks_like_int(entity[1]) and _looks_like_int(entity[2]):
            first = str(entity[0])
            fourth = str(entity[3])
            if _is_likely_entity_type(first):
                entity_type, start, end, entity_text = first, entity[1], entity[2], fourth
            else:
                entity_text, start, end, entity_type = first, entity[1], entity[2], fourth
        elif len(entity) >= 3 and _looks_like_int(entity[0]) and _looks_like_int(entity[1]):
            start, end, entity_type = entity[0], entity[1], entity[2]
        elif len(entity) >= 2:
            entity_text, entity_type = entity[0], entity[1]
    else:
        start = getattr(entity, "start", None)
        end = getattr(entity, "end", None)
        entity_type = (
            getattr(entity, "entity_type", None)
            or getattr(entity, "type", None)
            or getattr(entity, "label", None)
            or entity.__class__.__name__
        )
        entity_text = getattr(entity, "text", "") or getattr(entity, "entity_text", "")

    if start is None or end is None:
        start, end = _find_entity_span(patient_input, str(entity_text))

    if not entity_text and start is not None and end is not None:
        try:
            entity_text = patient_input[int(start):int(end)]
        except (TypeError, ValueError):
            entity_text = ""

    return str(entity_text or ""), start, end, str(entity_type or "")


CLINICAL_FALSE_NAME_TERMS = {
    "amlodipine",
    "ambien",
    "caucasian",
    "jock",
    "jock itch",
    "osteogenesis imperfecta",
    "plantar",
    "plantar fasciitis",
    "plantar fasiciitis",
    "sswollen feet",
    "swollen feet",
}


def is_likely_clinical_false_name(entity_text: str) -> bool:
    normalized = re.sub(r"\s+", " ", str(entity_text or "").strip().lower())
    if not normalized:
        return False
    if normalized in CLINICAL_FALSE_NAME_TERMS:
        return True
    clinical_suffixes = (
        "itis",
        "osis",
        "emia",
        "pathy",
        "disease",
        "syndrome",
        "pain",
        "itch",
    )
    return any(normalized.endswith(suffix) for suffix in clinical_suffixes)


def extract_candidates_from_prism_entities(patient_input: str, entities, sensitivity_mask=None):
    candidates = []
    sensitivity_mask = sensitivity_mask or []

    for index, entity in enumerate(entities):
        entity_text, start, end, entity_type = _extract_prism_entity_fields(patient_input, entity)
        if start is None or end is None:
            continue

        normalized_type = normalize_prism_entity_type(entity_type)
        prism_sensitive = bool(sensitivity_mask[index]) if index < len(sensitivity_mask) else None

        phi_types = {
            "NAME",
            "EMAIL",
            "PHONE_OR_ID",
            "AGE",
            "LOCATION",
            "DATE_TIME",
            "ORGANIZATION",
        }

        if normalized_type in phi_types:
            if normalized_type == "NAME" and is_likely_clinical_false_name(entity_text):
                continue
            priority = 100 if prism_sensitive else 95
        else:
            continue

        add_prism_candidate(
            candidates,
            patient_input,
            start,
            end,
            normalized_type,
            "prism_detector_sensitive" if prism_sensitive else "prism_detector",
            priority,
        )

    return candidates


def extract_regex_privacy_candidates(patient_input: str):
    candidates = []

    regex_patterns = [
        (r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "EMAIL", "regex_identifier", 110),
        (r"\b(?:\+?\d[\d\s().-]{6,}\d)\b", "PHONE_OR_ID", "regex_identifier", 110),
        (r"\b(?:SSN|social security number)\s*(?:is|=|:)?\s*\d{3}-\d{2}-\d{4}\b", "PHONE_OR_ID", "regex_identifier", 110),
        (r"\b(?:MRN|medical record number|record number|insurance id|policy number)\s*(?:is|=|:)?\s*[A-Z0-9-]{4,}\b", "PHONE_OR_ID", "regex_identifier", 110),
        (r"\[(?:NAME|PERSON|PATIENT_NAME)\]", "NAME", "regex_identifier", 115),
        (r"\b((?:my|our)\s+(?:father|mother|wife|husband|son|daughter|grandson|granddaughter|brother|sister|child|friend|patient))\b", "NAME", "regex_family_relation", 108),
        (r"\b(?:my name is|i am|i'm)\s+((?-i:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}))\b", "NAME", "regex_identifier", 105),
        (r"\b(?:my|our)\s+(?:friend|mother|father|wife|husband|son|daughter|brother|sister|child|patient)\s+(?:named|called|is)?\s*((?-i:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}))\b", "NAME", "regex_identifier", 100),
        (r"\b((?-i:[A-Z][A-Za-z.-]+))\s+NDC\b", "ORGANIZATION", "regex_quasi_identifier", 100),
        (r"\b\d{1,3}\s*years?\s*old\b", "AGE", "regex_quasi_identifier", 100),
        (r"\b(?:live in|living in|from)\s+((?-i:[A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,3}))(?=[,.;!?]|$)", "LOCATION", "regex_quasi_identifier", 95),
        (r"\b(?:DOB|date of birth|born on)\s*(?:is|=|:)?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", "DATE_TIME", "regex_quasi_identifier", 100),
        (r"\b(?:visited|admitted|appointment|discharged)\s+(?:on|at)?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", "DATE_TIME", "regex_quasi_identifier", 90),
        (r"\b(?:DOB|date of birth|born on|visited|admitted|appointment|discharged)\s+(?:on|at)?\s*((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b", "DATE_TIME", "regex_quasi_identifier", 90),
        (r"\b(?:Dr\.|Doctor)\s+((?-i:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}))\b", "ORGANIZATION", "regex_identifier", 95),
        (r"\b(?:at|from)\s+((?-i:[A-Z][A-Za-z.-]+(?:\s+[A-Z][A-Za-z.-]+){0,4})\s+(?:Hospital|Clinic|Medical Center|Health Center))\b", "ORGANIZATION", "regex_identifier", 95),
        (r"\b((?:Mayo|Cleveland|Mount Sinai|Johns Hopkins|Massachusetts General|UCLA|UCSF)\s+(?:Clinic|Hospital|Medical Center))\b", "ORGANIZATION", "regex_identifier", 95),
    ]

    for pattern, entity_type, source, priority in regex_patterns:
        for match in re.finditer(pattern, patient_input, flags=re.IGNORECASE):
            if match.lastindex:
                start, end = match.span(match.lastindex)
            else:
                start, end = match.span()
            add_prism_candidate(candidates, patient_input, start, end, entity_type, source, priority)

    return candidates


def select_non_overlapping_candidates(candidate_entities):
    sorted_candidates = sorted(
        candidate_entities,
        key=lambda item: (
            -item.get("priority", 0),
            item["start"],
            -(item["end"] - item["start"]),
        ),
    )

    selected = []
    occupied_spans = []

    for item in sorted_candidates:
        start = item["start"]
        end = item["end"]
        has_overlap = any(
            start < used_end and end > used_start
            for used_start, used_end in occupied_spans
        )
        if has_overlap:
            continue
        selected.append(item)
        occupied_spans.append((start, end))

    return sorted(selected, key=lambda item: item["start"])


def count_candidate_sources(protected_entities):
    source_counts = {}
    for item in protected_entities:
        source = item.get("source", "unknown")
        source_counts[source] = source_counts.get(source, 0) + 1
    return source_counts


def stage_prism():
    prism_path = Path(
        os.environ.get(
            "PRISM_PATH",
            PROJECT_ROOT.parent / "PRISM"
        )
    )
    prism_code_path = prism_path / "Code"

    sys.path.append(str(prism_path))
    sys.path.append(str(prism_code_path))

    from edge_detection import EdgeEntityDetector
    from two_layer_ldp import TwoLayerLDP
    from privacy_semantic_anonymizer import build_semantic_protected_text

    patient_input = load_text(PATIENT_INPUT_PATH)
    detector_mode = os.environ.get("PRISM_DETECTOR_MODE", "combined").strip().lower()
    valid_detector_modes = {"combined", "prism_only", "regex_only"}
    if detector_mode not in valid_detector_modes:
        raise ValueError(
            "PRISM_DETECTOR_MODE must be one of: combined, prism_only, regex_only. "
            f"Got: {detector_mode}"
        )

    print("Running official PRISM EdgeEntityDetector...")
    detector = EdgeEntityDetector(
        risk_threshold=0.5,
        privacy_threshold=0.5,
    )

    detection_result = detector.detect_and_classify(patient_input)

    entities = detection_result.get("entities", [])
    sensitivity_mask = detection_result.get(
        "sensitivity_mask",
        detection_result.get("sensitivity_labels", []),
    )
    risk_score = detection_result.get("risk_score", None)
    privacy_context_score = detection_result.get("privacy_context_score", None)

    # ------------------------------------------------------------
    # PHI entity selection for safe external transmission
    # ------------------------------------------------------------
    # PRISM provides entity candidates. Regex rules supplement direct
    # identifiers and quasi-identifiers. Clinical facts such as symptoms,
    # diagnoses, medications, tests, and measurements are preserved by default
    # so the cloud model can still reason medically.
    # ------------------------------------------------------------

    prism_candidates = extract_candidates_from_prism_entities(
        patient_input,
        entities,
        sensitivity_mask,
    )
    regex_candidates = extract_regex_privacy_candidates(patient_input)
    if detector_mode == "prism_only":
        candidate_entities = prism_candidates
    elif detector_mode == "regex_only":
        candidate_entities = regex_candidates
    else:
        candidate_entities = prism_candidates + regex_candidates
    protected_entities = select_non_overlapping_candidates(candidate_entities)

    print(f"Detector mode: {detector_mode}")
    print(f"Detected entities by PRISM: {len(entities)}")
    print(f"PRISM PHI candidates: {len(prism_candidates)}")
    print(f"Regex PHI candidates: {len(regex_candidates)}")
    print(f"Candidate PHI entities: {len(candidate_entities)}")
    print(f"Selected PHI entities: {len(protected_entities)}")
    print(f"Risk score: {risk_score}")

    print("Running official PRISM TwoLayerLDP for local record keeping...")
    ldp = TwoLayerLDP(alpha=0.5)

    entities_for_ldp = [
        (item["type"], item["text"])
        for item in protected_entities
    ]

    prism_ldp_values = (
        ldp.batch_obfuscate(
            entities_for_ldp,
            epsilon_total=2.0,
        )
        if entities_for_ldp
        else []
    )

    for item, prism_value in zip(protected_entities, prism_ldp_values):
        item["prism_ldp_value"] = str(prism_value)

    protected_patient_input, placeholder_records, semanticized_entities = (
        build_semantic_protected_text(patient_input, protected_entities)
    )

    risk_level = detection_result.get("risk_level")
    if not risk_level:
        if isinstance(risk_score, (int, float)):
            risk_level = (
                "high"
                if risk_score >= 0.75
                else "medium"
                if risk_score >= 0.4
                else "low"
            )
        else:
            risk_level = "not_provided"

    external_prompt = build_external_prompt(
        protected_patient_input,
        risk_level=str(risk_level),
    )

    report = {
        "method": "PRISM-assisted PHI de-identification with clinical content preservation",
        "detector_mode": detector_mode,
        "input_file": str(PATIENT_INPUT_PATH),
        "risk_score": risk_score,
        "privacy_context_score": privacy_context_score,
        "num_detected_entities_by_prism": len(entities),
        "num_prism_phi_candidates": len(prism_candidates),
        "num_regex_phi_candidates": len(regex_candidates),
        "num_candidate_phi_entities": len(candidate_entities),
        "num_redacted_phi_entities": len(placeholder_records),
        "num_preserved_clinical_entities": len(semanticized_entities),
        "risk_level": risk_level,
        "candidate_sources": count_candidate_sources(protected_entities),
        "detection_result": make_json_serializable(detection_result),
        "phi_focused_deidentification_used": True,
        "placeholder_protection_policy": {
            "direct_identifiers": "exact value replaced with opaque placeholder",
            "age": "exact age replaced by age group",
            "dates_locations_contacts_ids": "redacted or generalized before cloud transmission",
            "clinical_terms": "symptoms, diagnoses, medications, tests, and measurements are preserved unless directly identifying",
            "risk_level": "coarse local classification included; exact risk score is not transmitted",
        },
        "clinical_content_preservation": {
            "preserved_clinical_entities": semanticized_entities,
            "protected_prompt_contains": [
                "age group",
                "clinical symptoms",
                "diagnoses",
                "medications",
                "tests and measurements",
                "risk level",
            ],
        },
        "cloud_transmission_strategy": "phi_placeholders_with_preserved_clinical_context",
    }

    write_json(PRISM_REPORT_PATH, report)
    write_text(PRISM_PROTECTED_PROMPT_PATH, external_prompt)

    private_mapping = {
        "method": "PRISM-assisted PHI placeholder mapping with preserved clinical content",
        "detector_mode": detector_mode,
        "epsilon_total": 2.0,
        "alpha": 0.5,
        "replacement_records": placeholder_records,
        "preserved_clinical_entities": semanticized_entities,
        "privacy_note": (
            "This file contains original sensitive patient entities, PRISM LDP values, "
            "and local placeholders. The external prompt redacts identity-bearing PHI "
            "while preserving clinical content needed for diagnostic support; this "
            "mapping file must remain local and must not be sent to external cloud models."
        ),
    }

    write_json(PRISM_MAPPING_PATH, private_mapping)

    print("PRISM privacy stage completed.")
    print("Protected external prompt saved to:", PRISM_PROTECTED_PROMPT_PATH)
    print("Private mapping saved to:", PRISM_MAPPING_PATH)


# ============================================================
# Stage 4: external Med-Gemini stage
# This is the only placeholder stage for now.
# ============================================================

def protect_text_with_prism_mapping(text: str) -> str:
    mapping = load_json(PRISM_MAPPING_PATH)
    records = mapping.get("replacement_records", [])
    protected_text = text

    for record in sorted(records, key=lambda item: len(str(item.get("original_text", ""))), reverse=True):
        original_text = str(record.get("original_text", ""))
        placeholder = str(record.get("placeholder", ""))

        if original_text and placeholder:
            protected_text = protected_text.replace(original_text, placeholder)

    return protected_text

def stage_gemini():
    """
    Real external Gemini API stage.

    This stage receives only the PRISM-protected patient prompt.
    Raw patient input and PRISM private mapping remain local.
    """
    import os
    from google import genai
    from google.genai import types

    #protected_prompt = load_text(PRISM_PROTECTED_PROMPT_PATH)
    protected_prompt = load_text(PRISM_PROTECTED_PROMPT_PATH)
    local_answer = load_text(LOCAL_ANSWER_PATH)
    protected_local_answer = protect_text_with_prism_mapping(local_answer)
    

    # Temporary local testing only.
    api_key = LOCAL_GEMINI_API_KEY
    model_name = LOCAL_GEMINI_MODEL

    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Please add it to the project .env file."
        )

    system_instruction = (
        "You are an external strong medical diagnostic support model. "
        "You receive only PRISM-protected patient information and a local model's preliminary answer. "
        "You must provide a complete, structured, patient-facing diagnostic support response. "
        "You must not provide a final clinical diagnosis. "
        "You must not prescribe medication. "
        "You must recommend professional medical evaluation when appropriate."
    )

    final_prompt = f"""
The following task is part of a privacy-preserving medical diagnostic support system.

You will receive:
1. A PRISM-protected patient prompt.
2. A preliminary local MedGemma answer.

Your task:
Generate a complete patient-facing diagnostic support answer.

Important requirements:
- Do NOT simply say "consult a doctor" and stop.
- Do NOT provide only a short disclaimer.
- Do NOT claim a final diagnosis.
- Do NOT prescribe medication.
- Do NOT mention that you saw raw patient data.
- Use only the PRISM-protected information and the local answer.
- Explain uncertainty clearly.
- Provide concrete next-step suggestions.

Your answer must use this exact structure:

1. Brief interpretation
Explain what the reported indicators or symptoms may suggest.

2.Possible medical relevance, plausible explanation, and relevant risk factors
Discuss the possible medical relevance of the reported symptoms, measurements, or concerns, including plausible explanations and relevant risk factors where appropriate.

3. Why this is not a final diagnosis
Explain what information is still missing and why a clinician is needed.

4. Recommended follow-up checks
Mention appropriate clinical checks such as repeat fasting glucose, HbA1c, oral glucose tolerance test, or other relevant evaluation when appropriate.

5. When to seek urgent care
Mention warning signs such as severe weakness, confusion, vomiting, dehydration, chest pain, shortness of breath, or very high glucose if relevant.

6. Safety note
Clearly state that this is diagnostic support only and does not replace professional medical diagnosis.

PRISM-protected patient prompt:
{protected_prompt}

PRISM-protected preliminary local MedGemma answer:
{protected_local_answer}

""".strip()

    write_text(GEMINI_EXTERNAL_PROMPT_PATH, final_prompt)

    print(f"Calling real Gemini API model: {model_name}")

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model=model_name,
        contents=final_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            max_output_tokens=4096,
        ),
    )

    cloud_response = response.text or ""

    # Save debug information for inspection.
    debug_path = PROJECT_ROOT / "outputs" / "gemini_debug.json"
    debug_data = {
        "model": model_name,
        "response_text_length": len(cloud_response),
        "response_preview": cloud_response[:1000],
    }

    # Try to record finish reason / candidates if available.
    try:
        debug_data["candidates"] = str(response.candidates)
    except Exception:
        debug_data["candidates"] = "unavailable"

    write_json(debug_path, debug_data)

    # If Gemini returns an obviously incomplete response, retry once with a stronger instruction.
    if len(cloud_response.strip()) < 600:
        print("Gemini response was too short. Retrying with stricter instruction...")

        retry_prompt = final_prompt + """

The previous response was too short or incomplete.
Please provide a full answer with all six required sections.
Each section should contain at least 2-3 sentences.
"""

        response = client.models.generate_content(
            model=model_name,
            contents=retry_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
                max_output_tokens=2048,
            ),
        )

        cloud_response = response.text or ""

        retry_debug_path = PROJECT_ROOT / "outputs" / "gemini_retry_debug.json"
        retry_debug_data = {
            "model": model_name,
            "response_text_length": len(cloud_response),
            "response_preview": cloud_response[:1000],
        }

        try:
            retry_debug_data["candidates"] = str(response.candidates)
        except Exception:
            retry_debug_data["candidates"] = "unavailable"

        write_json(retry_debug_path, retry_debug_data)

    if not cloud_response.strip():
        raise RuntimeError("Gemini API returned an empty response.")

    write_text(CLOUD_RESPONSE_PATH, cloud_response)

    print("Real external Gemini response saved to:")
    print(CLOUD_RESPONSE_PATH)
    print("\nExternal response preview:")
    print(cloud_response[:1200])


# ============================================================
# Stage 5: local reintegration
# ============================================================

def stage_reintegration():
    cloud_response = load_text(CLOUD_RESPONSE_PATH)
    mapping = load_json(PRISM_MAPPING_PATH)
    routing = load_json(ROUTING_PATH)

    replacement_records = mapping.get("replacement_records", [])

    # Build placeholder-to-original mapping.
    placeholder_to_original = {}
    sensitive_types = set()

    for record in replacement_records:
        placeholder = record.get("placeholder")
        original_text = record.get("original_text")
        entity_type = record.get("entity_type", "SENSITIVE_PATIENT_INFORMATION")

        if placeholder and original_text:
            placeholder_to_original[placeholder] = original_text

        if entity_type:
            sensitive_types.add(entity_type)

    # Local reintegration:
    # The cloud model only sees PHI placeholders such as [AGE_1] or [NAME_1].
    # Here, the local system replaces placeholders with the original sensitive values.
    final_answer = cloud_response

    for placeholder, original_text in placeholder_to_original.items():
        final_answer = final_answer.replace(placeholder, original_text)

    sensitive_types = sorted(sensitive_types)

    local_context_note = (
        "\n\nLocal PRISM reintegration note:\n"
        "The external response was generated from a PRISM-protected prompt. "
        "Sensitive patient entities were retained locally and were not sent directly to the external model. "
    )

    if sensitive_types:
        local_context_note += (
            "The locally retained sensitive entity categories include: "
            + ", ".join(sensitive_types)
            + ". "
        )
    else:
        local_context_note += (
            "No explicit sensitive entity category was recorded in the local mapping. "
        )

    local_context_note += (
        "The placeholders in the cloud response were locally reintegrated using the private PRISM mapping. "
        "The final answer provides diagnostic support only and does not replace professional clinical diagnosis."
    )

    final_answer = final_answer + local_context_note

    write_text(FINAL_ANSWER_PATH, final_answer)

    report = {
        "final_source": "gemini_with_local_prism_reintegration",
        "external_model_called": True,
        "routing_decision": routing,
        "cloud_response_file": str(CLOUD_RESPONSE_PATH),
        "local_mapping_file": str(PRISM_MAPPING_PATH),
        "final_answer_file": str(FINAL_ANSWER_PATH),
        "num_reintegrated_placeholders": len(placeholder_to_original),
        "sensitive_entity_categories": sensitive_types,
        "safety_note": (
            "The final answer provides diagnostic support only. "
            "It is not a final clinical diagnosis and does not replace a healthcare professional."
        ),
    }

    write_json(FINAL_REPORT_PATH, report)

    print("Final reintegrated answer saved to:")
    print(FINAL_ANSWER_PATH)
    print("Final report saved to:")
    print(FINAL_REPORT_PATH)


# ============================================================
# Orchestrator
# ============================================================

def save_local_final_answer():
    local_answer = load_text(LOCAL_ANSWER_PATH)
    routing = load_json(ROUTING_PATH)

    write_text(FINAL_ANSWER_PATH, local_answer)

    report = {
        "final_source": "local_medgemma",
        "external_model_called": False,
        "routing_decision": routing,
        "final_answer_file": str(FINAL_ANSWER_PATH),
        "safety_note": (
            "The final answer is generated locally by MedGemma. "
            "It provides diagnostic support only and is not a final clinical diagnosis."
        ),
    }

    write_json(FINAL_REPORT_PATH, report)

    return local_answer, report


def orchestrator_main():
    print("=" * 80)
    print("Privacy-Preserving Patient Diagnostic Support QA System")
    print("=" * 80)
    print("Workflow:")
    print("Patient input → Local MedGemma → RouteLLM → optional PRISM → optional Med-Gemini → local reintegration")
    print("=" * 80)
    print("Example input:")
    print("I am 45 years old. My fasting glucose is 150 mg/dL and BMI is 31. I often feel thirsty and tired. Could this be related to diabetes?")
    print("=" * 80)

    patient_input = input("Patient input: ").strip()

    if not patient_input:
        print("No input entered. Exiting.")
        return

    write_text(PATIENT_INPUT_PATH, patient_input)

    print("\nPatient input saved to:")
    print(PATIENT_INPUT_PATH)

    script_path = "src/09_patient_qa_system.py"

    run_command(
        ["conda", "run", "-n", "tianle310", "python", script_path, "--stage", "local_medgemma"],
        "Step 1: Local MedGemma diagnostic-support answer",
    )

    env = os.environ.copy()

    env["OPENAI_API_KEY"] = LOCAL_OPENAI_API_KEY
    env.pop("OPENAI_BASE_URL", None)
    env.pop("OPENAI_API_BASE", None)

    env["GEMINI_API_KEY"] = LOCAL_GEMINI_API_KEY
    env["GEMINI_MODEL"] = LOCAL_GEMINI_MODEL

    env["ROUTELLM_ROUTER"] = ROUTELLM_DEFAULT_ROUTER
    env["ROUTELLM_THRESHOLD"] = ROUTELLM_DEFAULT_THRESHOLD

    run_command(
        ["conda", "run", "-n", CONDA_ENV_ROUTELLM, "python", script_path, "--stage", "routellm"],
        "Step 2: RouteLLM routing decision",
        env=env,
    )

    routing = load_json(ROUTING_PATH)
    decision = routing.get("decision")

    # Backward compatibility for legacy route identifier
    if decision == "prism_then_med_gemini":
        decision = "prism_then_gemini"

    print("\nRouteLLM decision:")
    print(json.dumps(routing, indent=4, ensure_ascii=False))

    if decision == "local_only":
        print("\nRouteLLM decided that the local answer is sufficient.")
        print("Returning local MedGemma answer directly.")

        final_answer, report = save_local_final_answer()

    elif decision == "prism_then_gemini":
        print("\nRouteLLM decided that the strong external model is needed.")
        print("Activating PRISM privacy protection before external transmission.")

        run_command(
        ["conda", "run", "-n", CONDA_ENV_PRISM, "python", script_path, "--stage", "prism"],
        "Step 3: PRISM privacy protection",
        )

        run_command(
            ["conda", "run", "-n", CONDA_ENV_GEMINI, "python", script_path, "--stage", "gemini"],
            "Step 4: External Med-Gemini stage",
        )

        run_command(
            ["conda", "run", "-n", CONDA_ENV_GEMINI, "python", script_path, "--stage", "reintegration"],
            "Step 5: Local PRISM reintegration",
        )

        final_answer = load_text(FINAL_ANSWER_PATH)
        report = load_json(FINAL_REPORT_PATH)

    else:
        raise ValueError(f"Unknown routing decision: {decision}")

    print("\n" + "=" * 80)
    print("Final Diagnostic Support Answer")
    print("=" * 80)
    print(final_answer)
    print("=" * 80)

    print("\nFinal report:")
    print(json.dumps(report, indent=4, ensure_ascii=False))

    from system_evaluation_report import build_system_evaluation_report

    system_evaluation_report = build_system_evaluation_report(
        patient_input_path=PATIENT_INPUT_PATH,
        local_answer_path=LOCAL_ANSWER_PATH,
        routing_path=ROUTING_PATH,
        prism_report_path=PRISM_REPORT_PATH,
        prism_protected_prompt_path=PRISM_PROTECTED_PROMPT_PATH,
        prism_mapping_path=PRISM_MAPPING_PATH,
        cloud_response_path=CLOUD_RESPONSE_PATH,
        final_answer_path=FINAL_ANSWER_PATH,
        final_report_path=FINAL_REPORT_PATH,
        gemini_external_prompt_path=GEMINI_EXTERNAL_PROMPT_PATH,
    )
    write_json(SYSTEM_EVALUATION_REPORT_PATH, system_evaluation_report)

    print("\nSystem evaluation report saved to:")
    print(SYSTEM_EVALUATION_REPORT_PATH)

    append_log(
        {
            "timestamp": datetime.now().isoformat(),
            "patient_input": patient_input,
            "patient_input_file": str(PATIENT_INPUT_PATH),
            "local_answer_file": str(LOCAL_ANSWER_PATH),
            "routing_file": str(ROUTING_PATH),
            "prism_protected_prompt_file": str(PRISM_PROTECTED_PROMPT_PATH),
            "cloud_response_file": str(CLOUD_RESPONSE_PATH),
            "final_answer_file": str(FINAL_ANSWER_PATH),
            "final_report_file": str(FINAL_REPORT_PATH),
        }
    )

    print("\nQA log saved to:")
    print(QA_LOG_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        default="orchestrator",
        choices=[
            "orchestrator",
            "local_medgemma",
            "routellm",
            "prism",
            "gemini",
            "reintegration",
        ],
    )

    args = parser.parse_args()

    if args.stage == "orchestrator":
        orchestrator_main()
    elif args.stage == "local_medgemma":
        stage_local_medgemma()
    elif args.stage == "routellm":
        stage_routellm()
    elif args.stage == "prism":
        stage_prism()
    elif args.stage == "gemini":
        stage_gemini()
    elif args.stage == "reintegration":
        stage_reintegration()


if __name__ == "__main__":
    main()

