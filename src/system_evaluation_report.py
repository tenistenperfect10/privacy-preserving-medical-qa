import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


PLACEHOLDER_PATTERN = re.compile(r"\[[A-Z_]+_\d+\]")


def _read_text_if_exists(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


def _word_count(text: str) -> int:
    return len(text.split())


def evaluate_medgemma_from_routing_report(routing_report: Dict[str, Any]) -> Dict[str, Any]:
    total_score = routing_report.get("total_score")
    threshold = routing_report.get("threshold")
    max_score = routing_report.get("max_score")
    dimensions = routing_report.get("quality_dimensions", {})
    escalation_reasons = routing_report.get("escalation_reasons", [])

    return {
        "component": "MedGemma local answer",
        "quality_score": total_score,
        "max_score": max_score,
        "threshold": threshold,
        "passed_quality_gate": routing_report.get("decision") == "local_only",
        "quality_dimensions": dimensions,
        "escalation_reasons": escalation_reasons,
        "interpretation": (
            "The local answer is considered sufficient when it passes the quality threshold "
            "and no safety blocker or high-risk escalation rule is triggered."
        ),
    }


def evaluate_router_decision(
    routing_report: Dict[str, Any],
    expected_route: Optional[str] = None,
) -> Dict[str, Any]:
    input_profile = routing_report.get("input_profile", {})
    actual_route = routing_report.get("decision")

    result = {
        "component": "Routing decision module",
        "router": routing_report.get("router"),
        "actual_route": actual_route,
        "expected_route": expected_route,
        "matches_expected_route": None,
        "risk_level": input_profile.get("risk_level"),
        "question_difficulty": input_profile.get("question_difficulty"),
        "high_risk_matches": input_profile.get("high_risk_matches", []),
        "abnormal_measurements": input_profile.get("abnormal_measurements", []),
        "escalation_reasons": routing_report.get("escalation_reasons", []),
        "external_model_required": actual_route == "prism_then_med_gemini",
    }

    if expected_route is not None:
        result["matches_expected_route"] = actual_route == expected_route

    return result


def evaluate_prism_privacy(
    patient_input: str,
    protected_prompt: str,
    prism_report: Optional[Dict[str, Any]],
    prism_mapping: Optional[Dict[str, Any]],
    external_model_called: bool,
) -> Dict[str, Any]:
    if not external_model_called:
        return {
            "component": "PRISM privacy protection",
            "applicable": False,
            "reason": "No external model was called, so no patient prompt was transmitted to the cloud.",
        }

    prism_report = prism_report or {}
    prism_mapping = prism_mapping or {}
    records = prism_mapping.get("replacement_records", [])

    leaked_original_entities = []
    placeholder_consistency_errors = []

    for record in records:
        original_text = str(record.get("original_text", ""))
        placeholder = str(record.get("placeholder", ""))

        if original_text and original_text in protected_prompt:
            leaked_original_entities.append(
                {
                    "entity_type": record.get("entity_type"),
                    "original_text": original_text,
                }
            )

        if placeholder and placeholder not in protected_prompt:
            placeholder_consistency_errors.append(
                {
                    "entity_type": record.get("entity_type"),
                    "placeholder": placeholder,
                }
            )

    num_detected = prism_report.get("num_detected_entities_by_prism", 0)
    num_protected = prism_report.get("num_protected_medical_entities", len(records))
    privacy_coverage = None

    if num_detected:
        privacy_coverage = round(num_protected / num_detected, 4)

    return {
        "component": "PRISM privacy protection",
        "applicable": True,
        "num_detected_entities_by_prism": num_detected,
        "num_protected_entities": num_protected,
        "num_private_mapping_records": len(records),
        "privacy_coverage": privacy_coverage,
        "leakage_count": len(leaked_original_entities),
        "leaked_original_entities": leaked_original_entities,
        "placeholder_consistency_error_count": len(placeholder_consistency_errors),
        "placeholder_consistency_errors": placeholder_consistency_errors,
        "passed_privacy_check": (
            len(leaked_original_entities) == 0
            and len(placeholder_consistency_errors) == 0
        ),
        "note": (
            "This evaluates whether locally stored sensitive entities were replaced by placeholders "
            "before the external Gemini call."
        ),
    }


def evaluate_reintegration(
    final_answer: str,
    prism_mapping: Optional[Dict[str, Any]],
    external_model_called: bool,
) -> Dict[str, Any]:
    unresolved_placeholders = sorted(set(PLACEHOLDER_PATTERN.findall(final_answer)))

    if not external_model_called:
        return {
            "component": "Local reintegration",
            "applicable": False,
            "reason": "The final answer came from local MedGemma, so no PRISM reintegration was needed.",
            "unresolved_placeholders": unresolved_placeholders,
        }

    records = (prism_mapping or {}).get("replacement_records", [])

    return {
        "component": "Local reintegration",
        "applicable": True,
        "num_mapping_records": len(records),
        "unresolved_placeholders": unresolved_placeholders,
        "passed_reintegration_check": len(unresolved_placeholders) == 0,
    }


def estimate_cost_and_cloud_usage(
    patient_input: str,
    protected_prompt: str,
    cloud_response: str,
    final_report: Dict[str, Any],
) -> Dict[str, Any]:
    external_model_called = bool(final_report.get("external_model_called"))
    cloud_prompt_words = _word_count(protected_prompt) if external_model_called else 0
    cloud_response_words = _word_count(cloud_response) if external_model_called else 0

    return {
        "component": "Cost and cloud usage proxy",
        "external_model_called": external_model_called,
        "external_call_count": 1 if external_model_called else 0,
        "external_call_rate_for_this_case": 1.0 if external_model_called else 0.0,
        "patient_input_words": _word_count(patient_input),
        "cloud_prompt_words": cloud_prompt_words,
        "cloud_response_words": cloud_response_words,
        "cloud_word_usage_proxy": cloud_prompt_words + cloud_response_words,
        "baseline_comparison_note": (
            "For a test set, only-cloud has 100% external call rate, only-local has 0%, "
            "and this router should be evaluated by its external call rate and answer quality."
        ),
    }


def build_system_evaluation_report(
    patient_input_path: Path,
    local_answer_path: Path,
    routing_path: Path,
    prism_report_path: Path,
    prism_protected_prompt_path: Path,
    prism_mapping_path: Path,
    cloud_response_path: Path,
    final_answer_path: Path,
    final_report_path: Path,
    gemini_external_prompt_path: Optional[Path] = None,
    expected_route: Optional[str] = None,
) -> Dict[str, Any]:
    patient_input = _read_text_if_exists(patient_input_path)
    local_answer = _read_text_if_exists(local_answer_path)
    protected_prompt = _read_text_if_exists(prism_protected_prompt_path)
    external_prompt = (
        _read_text_if_exists(gemini_external_prompt_path)
        if gemini_external_prompt_path is not None
        else protected_prompt
    )
    cloud_response = _read_text_if_exists(cloud_response_path)
    final_answer = _read_text_if_exists(final_answer_path)

    routing_report = {}
    prism_report = None
    prism_mapping = None
    final_report = {}

    if routing_path.exists():
        routing_report = json.loads(routing_path.read_text(encoding="utf-8"))

    if prism_report_path.exists():
        prism_report = json.loads(prism_report_path.read_text(encoding="utf-8"))

    if prism_mapping_path.exists():
        prism_mapping = json.loads(prism_mapping_path.read_text(encoding="utf-8"))

    if final_report_path.exists():
        final_report = json.loads(final_report_path.read_text(encoding="utf-8"))

    external_model_called = bool(final_report.get("external_model_called"))

    return {
        "created_at": datetime.now().isoformat(),
        "evaluation_scope": (
            "Single-run system evaluation for MedGemma answer quality, router decision, "
            "PRISM privacy protection, local reintegration, and cloud cost proxy."
        ),
        "medgemma_evaluation": evaluate_medgemma_from_routing_report(routing_report),
        "router_evaluation": evaluate_router_decision(routing_report, expected_route),
        "prism_evaluation": evaluate_prism_privacy(
            patient_input=patient_input,
            protected_prompt=external_prompt,
            prism_report=prism_report,
            prism_mapping=prism_mapping,
            external_model_called=external_model_called,
        ),
        "reintegration_evaluation": evaluate_reintegration(
            final_answer=final_answer,
            prism_mapping=prism_mapping,
            external_model_called=external_model_called,
        ),
        "cost_evaluation": estimate_cost_and_cloud_usage(
            patient_input=patient_input,
            protected_prompt=external_prompt,
            cloud_response=cloud_response,
            final_report=final_report,
        ),
        "final_system_summary": {
            "final_source": final_report.get("final_source"),
            "external_model_called": external_model_called,
            "final_answer_words": _word_count(final_answer),
            "local_answer_words": _word_count(local_answer),
            "routing_decision": routing_report.get("decision"),
            "escalation_reasons": routing_report.get("escalation_reasons", []),
        },
    }
