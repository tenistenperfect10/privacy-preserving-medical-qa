"""PHI-focused de-identification for cloud medical prompts.

This module intentionally protects identity-bearing information while
preserving clinical content.  It is designed to sit after PRISM/Presidio,
Philter/Phileas, or local regex detectors have produced candidate spans.

The cloud model should not see direct identifiers such as names, contact
details, locations, record numbers, or exact dates.  It should still see
clinically useful information such as symptoms, diagnoses, medications,
procedures, lab names, and measurement values whenever those values are not
themselves direct identifiers.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Tuple


NUMBER_RE = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)?")

DIRECT_PHI_TYPES = {
    "NAME",
    "PERSON",
    "EMAIL",
    "EMAIL_ADDRESS",
    "PHONE",
    "PHONE_NUMBER",
    "PHONE_OR_ID",
    "ID",
    "ACCOUNT",
    "SSN",
    "MRN",
    "MEDICAL_RECORD_NUMBER",
    "INSURANCE_ID",
    "ADDRESS",
    "LOCATION",
    "CITY",
    "COUNTRY",
    "GPE",
    "DATE",
    "DATE_TIME",
    "DOB",
    "URL",
    "IP_ADDRESS",
    "ORGANIZATION",
    "HOSPITAL",
    "DOCTOR",
    "PROVIDER",
}

QUASI_IDENTIFIER_TYPES = {
    "AGE",
}

CLINICAL_CONTENT_TYPES = {
    "MEDICAL_MEASUREMENT",
    "MEDICAL_CONDITION",
    "DISEASE",
    "DIAGNOSIS",
    "SYMPTOM",
    "MEDICATION",
    "DRUG",
    "PROCEDURE_OR_TEST",
    "PROCEDURE",
    "TEST",
    "LAB",
}


def _first_number(value: str) -> float | None:
    match = NUMBER_RE.search(value or "")
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", "."))
    except ValueError:
        return None


def _normalise_entity(entity: Any) -> Dict[str, Any]:
    if isinstance(entity, dict):
        return dict(entity)

    if isinstance(entity, (list, tuple)) and len(entity) >= 4:
        if _looks_like_int(entity[1]) and _looks_like_int(entity[2]):
            first = str(entity[0])
            fourth = str(entity[3])
            if _is_likely_entity_type(first):
                return {
                    "text": fourth,
                    "start": entity[1],
                    "end": entity[2],
                    "type": first,
                    "source": "prism",
                }
            return {
                "text": first,
                "start": entity[1],
                "end": entity[2],
                "type": fourth,
                "source": "prism",
            }
        if _looks_like_int(entity[0]) and _looks_like_int(entity[1]):
            return {
                "text": "",
                "start": entity[0],
                "end": entity[1],
                "type": entity[2],
                "source": "prism",
            }

    start = getattr(entity, "start", None)
    end = getattr(entity, "end", None)
    entity_type = (
        getattr(entity, "entity_type", None)
        or getattr(entity, "type", None)
        or getattr(entity, "label", None)
    )
    if start is not None and end is not None and entity_type is not None:
        return {
            "text": getattr(entity, "text", "") or getattr(entity, "entity_text", ""),
            "start": start,
            "end": end,
            "type": entity_type,
            "source": "prism",
        }

    raise TypeError(f"Unsupported entity format: {type(entity)!r}")


def _looks_like_int(value: Any) -> bool:
    try:
        int(value)
        return True
    except (TypeError, ValueError):
        return False


def _is_likely_entity_type(value: str) -> bool:
    normalized = _normalise_entity_type(value)
    return normalized in DIRECT_PHI_TYPES or normalized in QUASI_IDENTIFIER_TYPES or normalized in CLINICAL_CONTENT_TYPES


def _normalise_entity_type(entity_type: str) -> str:
    raw_type = str(entity_type or "UNKNOWN").upper()

    if any(key in raw_type for key in ("PERSON", "PATIENT_NAME", "NAME")):
        return "NAME"
    if "EMAIL" in raw_type:
        return "EMAIL"
    if any(key in raw_type for key in ("PHONE", "CONTACT")):
        return "PHONE_OR_ID"
    if raw_type in {"ID", "IDENTIFIER", "ID_NUMBER"} or any(
        key in raw_type for key in ("SSN", "MRN", "RECORD", "INSURANCE", "ACCOUNT", "LICENSE")
    ):
        return "PHONE_OR_ID"
    if "AGE" in raw_type:
        return "AGE"
    if any(key in raw_type for key in ("ADDRESS", "LOCATION", "CITY", "COUNTRY", "GPE")):
        return "LOCATION"
    if any(key in raw_type for key in ("DATE", "TIME", "DOB")):
        return "DATE_TIME"
    if any(key in raw_type for key in ("HOSPITAL", "CLINIC", "ORGANIZATION", "ORG", "DOCTOR", "PROVIDER")):
        return "ORGANIZATION"
    if any(key in raw_type for key in ("MEDICATION", "DRUG", "SUPPLEMENT")):
        return "MEDICATION"
    if any(key in raw_type for key in ("DISEASE", "CONDITION", "DIAGNOSIS", "PROBLEM")):
        return "MEDICAL_CONDITION"
    if "SYMPTOM" in raw_type:
        return "SYMPTOM"
    if any(key in raw_type for key in ("PROCEDURE", "TEST", "LAB")):
        return "PROCEDURE_OR_TEST"
    if any(key in raw_type for key in ("MEASUREMENT", "GLUCOSE", "BMI", "BLOOD_PRESSURE", "HBA1C", "A1C")):
        return "MEDICAL_MEASUREMENT"

    return raw_type or "UNKNOWN"


def _age_label(entity_text: str) -> str:
    value = _first_number(entity_text)
    if value is None:
        return "age group"
    if value < 18:
        return "pediatric age group"
    if value < 30:
        return "young adult age group"
    if value < 45:
        return "adult age group"
    if value < 65:
        return "middle-aged adult age group"
    return "older adult age group"


def classify_entity_policy(entity_type: str, entity_text: str, context: str = "") -> Tuple[str, str]:
    """Return (policy_mode, label) for a detected entity.

    policy_mode values:
    - redact_phi: replace direct identity-bearing PHI with a placeholder.
    - generalize_phi: replace quasi-identifiers with coarse categories.
    - preserve_clinical: keep clinical content in the cloud prompt.
    """
    del context
    del entity_text

    entity_type = _normalise_entity_type(entity_type)

    if entity_type == "AGE":
        return "generalize_phi", "age group"

    if entity_type in DIRECT_PHI_TYPES:
        labels = {
            "NAME": "personal name hidden",
            "EMAIL": "email address hidden",
            "PHONE_OR_ID": "contact or record identifier hidden",
            "LOCATION": "geographic location hidden",
            "DATE_TIME": "date or time detail hidden",
            "ORGANIZATION": "organization or care provider hidden",
        }
        return "redact_phi", labels.get(entity_type, "identity-bearing detail hidden")

    if entity_type in CLINICAL_CONTENT_TYPES:
        return "preserve_clinical", "clinical content preserved"

    return "redact_phi", "potentially identifying detail hidden"


def _placeholder_for(entity_type: str, counter: int, label: str) -> str:
    return f"[{entity_type}_{counter}: {label}]"


def build_semantic_protected_text(
    text: str,
    entities: Iterable[Any],
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build a PHI-redacted cloud prompt while preserving clinical details.

    The function name is kept for compatibility with the existing pipeline.
    The behavior is now PHI-focused rather than medically over-anonymizing:
    direct identifiers are redacted, exact age is generalized, and clinical
    entities are left intact unless upstream labels them as direct PHI.
    """
    normalised: List[Dict[str, Any]] = []
    for raw_entity in entities:
        entity = _normalise_entity(raw_entity)
        entity_text = str(entity.get("text", ""))
        try:
            start = int(entity.get("start", 0))
            end = int(entity.get("end", start + len(entity_text)))
        except (TypeError, ValueError):
            continue
        if not entity_text or start < 0 or end <= start or end > len(text):
            if start >= 0 and end > start and end <= len(text):
                entity_text = text[start:end]
            else:
                continue
        entity_type = _normalise_entity_type(
            str(entity.get("type") or entity.get("entity_type") or "UNKNOWN")
        )
        normalised.append({**entity, "text": entity_text, "start": start, "end": end, "type": entity_type})

    normalised.sort(key=lambda item: (item["start"], -item["end"]))

    selected: List[Dict[str, Any]] = []
    occupied_until = -1
    for entity in normalised:
        if entity["start"] < occupied_until:
            continue
        selected.append(entity)
        occupied_until = entity["end"]

    counters: Dict[str, int] = {}
    replacement_records: List[Dict[str, Any]] = []
    preserved_clinical_entities: List[Dict[str, Any]] = []
    replacements: List[Dict[str, Any]] = []

    for entity in selected:
        entity_type = entity["type"]
        entity_text = entity["text"]
        context = text[max(0, entity["start"] - 45): min(len(text), entity["end"] + 45)]
        policy_mode, label = classify_entity_policy(entity_type, entity_text, context)

        if policy_mode == "preserve_clinical":
            preserved_clinical_entities.append(
                {
                    "original_text": entity_text,
                    "entity_type": entity_type,
                    "start": entity["start"],
                    "end": entity["end"],
                    "source": entity.get("source", "unknown"),
                    "policy_mode": policy_mode,
                    "semantic_label": label,
                }
            )
            continue

        if policy_mode == "generalize_phi" and entity_type == "AGE":
            label = _age_label(entity_text)

        counters[entity_type] = counters.get(entity_type, 0) + 1
        placeholder = _placeholder_for(entity_type, counters[entity_type], label)

        record = {
            "placeholder": placeholder,
            "original_text": entity_text,
            "entity_type": entity_type,
            "start": entity["start"],
            "end": entity["end"],
            "source": entity.get("source", "unknown"),
            "policy_mode": policy_mode,
            "semantic_label": label,
        }
        if "prism_ldp_value" in entity:
            record["prism_ldp_value"] = str(entity["prism_ldp_value"])

        replacement_records.append(record)
        replacements.append({**entity, "placeholder": placeholder})

    protected_text = text
    for entity in sorted(replacements, key=lambda item: item["start"], reverse=True):
        protected_text = (
            protected_text[:entity["start"]]
            + entity["placeholder"]
            + protected_text[entity["end"]:]
        )

    return protected_text, replacement_records, preserved_clinical_entities
