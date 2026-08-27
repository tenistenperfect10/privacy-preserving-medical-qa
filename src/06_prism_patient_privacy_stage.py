import json
import sys
from pathlib import Path


PROJECT_ROOT = Path("/home/tianle/Yu")
PRISM_PATH = PROJECT_ROOT / "PRISM"
PRISM_CODE_PATH = PRISM_PATH / "Code"

sys.path.append(str(PRISM_PATH))
sys.path.append(str(PRISM_CODE_PATH))

from edge_detection import EdgeEntityDetector
from two_layer_ldp import TwoLayerLDP
from privacy_semantic_anonymizer import build_semantic_protected_text


PATIENT_INPUT_PATH = PROJECT_ROOT / "outputs" / "current_patient_input.txt"

PRISM_REPORT_PATH = PROJECT_ROOT / "outputs" / "prism_patient_report.json"
PRISM_PROTECTED_PROMPT_PATH = PROJECT_ROOT / "outputs" / "prism_protected_patient_prompt.txt"
PRISM_MAPPING_PATH = PROJECT_ROOT / "outputs" / "prism_patient_mapping_private.json"


def load_patient_input() -> str:
    if not PATIENT_INPUT_PATH.exists():
        raise FileNotFoundError(f"Patient input not found: {PATIENT_INPUT_PATH}")
    return PATIENT_INPUT_PATH.read_text(encoding="utf-8")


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


def main():
    print("Loading original patient input...")
    patient_input = load_patient_input()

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

    protected_entities = []
    for entity, mask in zip(entities, sensitivity_mask):
        if mask != 1:
            continue

        if isinstance(entity, dict):
            protected_entities.append(
                {
                    "text": str(entity.get("text", "")),
                    "start": int(entity.get("start", 0)),
                    "end": int(entity.get("end", 0)),
                    "type": str(
                        entity.get(
                            "type",
                            entity.get("entity_type", "OTHER_SENSITIVE"),
                        )
                    ),
                    "source": "prism",
                }
            )
        else:
            if len(entity) >= 4:
                entity_type, start, end, entity_text = entity
            else:
                continue
            protected_entities.append(
                {
                    "text": str(entity_text),
                    "start": int(start),
                    "end": int(end),
                    "type": str(entity_type),
                    "source": "prism",
                }
            )

    print(f"Detected entities: {len(entities)}")
    print(f"Protected entities: {len(protected_entities)}")
    print(f"Risk score: {risk_score}")

    print("Running official PRISM TwoLayerLDP...")
    ldp = TwoLayerLDP(alpha=0.5)

    entities_for_ldp = [
        (item["type"], item["text"])
        for item in protected_entities
    ]

    obfuscated_values = (
        ldp.batch_obfuscate(
            entities_for_ldp,
            epsilon_total=2.0,
        )
        if entities_for_ldp
        else []
    )

    for item, obfuscated in zip(protected_entities, obfuscated_values):
        item["prism_ldp_value"] = str(obfuscated)

    protected_patient_input, replacement_records, semanticized_entities = (
        build_semantic_protected_text(patient_input, protected_entities)
    )

    risk_level = detection_result.get("risk_level")
    if not risk_level:
        try:
            numeric_risk_score = float(risk_score)
        except (TypeError, ValueError):
            numeric_risk_score = None
        if numeric_risk_score is None:
            risk_level = "not_provided"
        elif numeric_risk_score >= 0.75:
            risk_level = "high"
        elif numeric_risk_score >= 0.40:
            risk_level = "medium"
        else:
            risk_level = "low"

    external_prompt = build_external_prompt(
        protected_patient_input,
        risk_level=str(risk_level),
    )

    report = {
        "method": "PRISM-assisted PHI de-identification with clinical content preservation",
        "input_file": str(PATIENT_INPUT_PATH),
        "risk_score": risk_score,
        "privacy_context_score": privacy_context_score,
        "num_detected_entities": len(entities),
        "num_redacted_phi_entities": len(replacement_records),
        "num_preserved_clinical_entities": len(semanticized_entities),
        "risk_level": risk_level,
        "placeholder_policy": {
            "direct_identifiers": "opaque_local_placeholder",
            "exact_age": "age_group",
            "dates_locations_contacts_ids": "redacted or generalized before cloud transmission",
            "clinical_terms": "symptoms, diagnoses, medications, tests, and measurements are preserved unless directly identifying",
            "risk_level": "coarse_safety_signal",
        },
        "clinical_content_preservation": {
            "preserved_clinical_entities": semanticized_entities,
            "protected_prompt_preserves_clinical_content": True,
        },
        "detection_result": make_json_serializable(detection_result),
    }

    PRISM_REPORT_PATH.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    PRISM_PROTECTED_PROMPT_PATH.write_text(
        external_prompt,
        encoding="utf-8",
    )

    private_mapping = {
        "method": "PRISM-assisted PHI placeholder mapping with preserved clinical content",
        "epsilon_total": 2.0,
        "alpha": 0.5,
        "replacement_records": replacement_records,
        "preserved_clinical_entities": semanticized_entities,
        "privacy_note": (
            "Original sensitive values, raw PRISM/LDP outputs, and placeholder mappings stay local. "
            "The external prompt redacts identity-bearing PHI while preserving clinical content."
        ),
    }

    PRISM_MAPPING_PATH.write_text(
        json.dumps(private_mapping, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("PRISM privacy stage completed.")
    print("Protected external prompt saved to:", PRISM_PROTECTED_PROMPT_PATH)
    print("Private mapping saved to:", PRISM_MAPPING_PATH)


if __name__ == "__main__":
    main()
