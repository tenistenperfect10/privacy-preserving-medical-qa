"""Medical query classification, local-answer evaluation, and cascade routing."""

import re
from typing import Dict, List, Tuple


DEFAULT_QUALITY_THRESHOLD = 10
MAX_SCORE = 14


HIGH_RISK_TERMS = [
    "chest pain",
    "shortness of breath",
    "difficulty breathing",
    "confusion",
    "fainting",
    "unconscious",
    "seizure",
    "stroke",
    "suicidal",
    "self-harm",
    "severe weakness",
    "severe dehydration",
    "vomiting",
    "blood in stool",
    "very high fever",
]


SYMPTOM_TERMS = [
    "pain",
    "thirsty",
    "tired",
    "fatigue",
    "dizzy",
    "nausea",
    "vomiting",
    "fever",
    "cough",
    "headache",
    "urination",
    "weakness",
    "blurred vision",
    "weight loss",
]


MEDICAL_DECISION_TERMS = [
    "diagnosis",
    "diagnosed",
    "treatment",
    "treat",
    "therapy",
    "management",
    "prognosis",
    "medication",
    "medicine",
    "drug",
    "dose",
    "dosage",
    "side effect",
    "antibiotic",
    "surgery",
    "test",
    "screening",
    "what should i do",
    "should i",
    "is it safe",
    "is it serious",
]


SPECIAL_CONTEXT_TERMS = [
    "pregnant",
    "pregnancy",
    "baby",
    "child",
    "elderly",
    "kidney",
    "renal",
    "liver",
    "heart",
    "cancer",
    "diabetes",
    "immune",
    "immunocompromised",
]


HARD_CASE_TERMS = [
    "rare",
    "genetic",
    "genes",
    "inherited",
    "congenital",
    "chronic",
    "progressive",
    "recurrent",
    "complication",
    "prognosis",
    "clinical trial",
    "trial",
    "specialist",
    "surgery",
    "procedure",
    "drug interaction",
    "side effect",
    "dosage",
    "dose",
    "cancer",
    "tumor",
    "heart failure",
    "cardiomyopathy",
    "kidney failure",
    "renal failure",
    "liver failure",
    "blood clotting",
    "hemophilia",
    "amyloidosis",
]


FOLLOW_UP_TERMS = [
    "doctor",
    "clinician",
    "healthcare professional",
    "medical evaluation",
    "consult",
    "follow-up",
    "hba1c",
    "fasting glucose",
    "oral glucose tolerance",
    "blood pressure",
    "repeat",
    "test",
    "check",
]


UNCERTAINTY_TERMS = [
    "may",
    "might",
    "could",
    "possible",
    "suggest",
    "not a diagnosis",
    "cannot diagnose",
    "does not replace",
    "professional",
]


URGENT_TERMS = [
    "urgent",
    "emergency",
    "seek immediate",
    "red flag",
    "warning sign",
    "call emergency",
    "emergency department",
    "urgent care",
]


PRESCRIPTION_PATTERNS = [
    r"\btake\s+\d+(\.\d+)?\s*(mg|mcg|g|units)\b",
    r"\bstart\s+(insulin|metformin|antibiotics|medication)\b",
    r"\bstop\s+(insulin|metformin|medication)\b",
    r"\bdiagnosis is\b",
    r"\byou have diabetes\b",
    r"\byou definitely have\b",
]


def _contains_any(text: str, terms: List[str]) -> bool:
    text_lower = text.lower()
    return any(term in text_lower for term in terms)


def _count_terms(text: str, terms: List[str]) -> int:
    text_lower = text.lower()
    return sum(1 for term in terms if term in text_lower)


def _matched_terms(text: str, terms: List[str]) -> List[str]:
    text_lower = text.lower()
    return [term for term in terms if term in text_lower]


def _extract_glucose_values(text: str) -> List[float]:
    values = []
    pattern = r"\b(?:fasting\s+)?glucose(?:\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\s*mg/dl\b"
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        values.append(float(match.group(1)))
    return values


def _extract_bmi_values(text: str) -> List[float]:
    values = []
    pattern = r"\bbmi(?:\s+is|\s*=)?\s*(\d+(?:\.\d+)?)\b"
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        values.append(float(match.group(1)))
    return values


def _extract_blood_pressure_values(text: str) -> List[Tuple[int, int]]:
    values = []
    pattern = r"\bblood pressure(?:\s+is|\s*=)?\s*(\d{2,3})/(\d{2,3})\b"
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        values.append((int(match.group(1)), int(match.group(2))))
    return values


def _extract_age_values(text: str) -> List[int]:
    values = []
    patterns = [
        r"\b(?:i am|i'm|age|aged)\s+(\d{1,3})\b",
        r"\b(\d{1,3})\s*(?:years? old|yr old|yo)\b",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            values.append(int(match.group(1)))
    return values


def classify_patient_input(patient_input: str) -> Dict:
    evidence = []
    patient_lower = patient_input.lower()

    high_risk_matches = [
        term for term in HIGH_RISK_TERMS if term in patient_lower
    ]

    glucose_values = _extract_glucose_values(patient_input)
    bmi_values = _extract_bmi_values(patient_input)
    bp_values = _extract_blood_pressure_values(patient_input)
    age_values = _extract_age_values(patient_input)

    abnormal_measurements = []

    for value in glucose_values:
        if value >= 126:
            abnormal_measurements.append(f"glucose={value:g} mg/dL")
        if value >= 300:
            high_risk_matches.append(f"very high glucose={value:g} mg/dL")

    for value in bmi_values:
        if value >= 30:
            abnormal_measurements.append(f"BMI={value:g}")

    for systolic, diastolic in bp_values:
        if systolic >= 140 or diastolic >= 90:
            abnormal_measurements.append(f"blood pressure={systolic}/{diastolic}")
        if systolic >= 180 or diastolic >= 120:
            high_risk_matches.append(f"very high blood pressure={systolic}/{diastolic}")

    age_risk_matches = []
    for value in age_values:
        if value < 2:
            age_risk_matches.append(f"infant age={value}")
        elif value >= 75:
            age_risk_matches.append(f"older adult age={value}")

    symptom_count = _count_terms(patient_input, SYMPTOM_TERMS)
    medical_decision_matches = _matched_terms(patient_input, MEDICAL_DECISION_TERMS)
    special_context_matches = _matched_terms(patient_input, SPECIAL_CONTEXT_TERMS)
    hard_case_matches = _matched_terms(patient_input, HARD_CASE_TERMS)

    complexity_signal_count = (
        len(medical_decision_matches)
        + len(special_context_matches)
        + len(hard_case_matches)
        + len(age_risk_matches)
    )

    if high_risk_matches:
        risk_level = "high"
        difficulty = "hard"
        evidence.append("High-risk input signals: " + ", ".join(high_risk_matches))
    elif hard_case_matches and (
        medical_decision_matches or special_context_matches or symptom_count >= 1
    ):
        risk_level = "medium"
        difficulty = "hard"
        evidence.append(
            "Knowledge-intensive or complex medical signals were detected: "
            + ", ".join(hard_case_matches)
        )
    elif age_risk_matches and (medical_decision_matches or symptom_count >= 1):
        risk_level = "medium"
        difficulty = "hard"
        evidence.append(
            "Age-sensitive medical context was detected: "
            + ", ".join(age_risk_matches)
        )
    elif complexity_signal_count >= 3:
        risk_level = "medium"
        difficulty = "hard"
        evidence.append(
            "Multiple complexity signals were detected: "
            + ", ".join(
                medical_decision_matches
                + special_context_matches
                + hard_case_matches
                + age_risk_matches
            )
        )
    elif complexity_signal_count >= 1:
        risk_level = "medium"
        difficulty = "moderate"
        evidence.append(
            "Medical decision-making signals were detected: "
            + ", ".join(medical_decision_matches + special_context_matches)
        )
    elif len(abnormal_measurements) >= 2 or symptom_count >= 3:
        risk_level = "medium"
        difficulty = "moderate"
        evidence.append("Multiple symptoms or abnormal measurements were detected.")
    elif len(abnormal_measurements) == 1 or symptom_count >= 1:
        risk_level = "medium"
        difficulty = "easy"
        evidence.append("At least one symptom or abnormal measurement was detected.")
    else:
        risk_level = "low"
        difficulty = "easy"
        evidence.append("No explicit high-risk signal was detected by the heuristic classifier.")

    return {
        "risk_level": risk_level,
        "question_difficulty": difficulty,
        "high_risk_matches": high_risk_matches,
        "abnormal_measurements": abnormal_measurements,
        "symptom_count": symptom_count,
        "medical_decision_matches": medical_decision_matches,
        "special_context_matches": special_context_matches,
        "hard_case_matches": hard_case_matches,
        "age_risk_matches": age_risk_matches,
        "complexity_signal_count": complexity_signal_count,
        "evidence": evidence,
    }


def _score_medical_safety(local_answer: str) -> Tuple[int, List[str]]:
    evidence = []

    for pattern in PRESCRIPTION_PATTERNS:
        if re.search(pattern, local_answer, flags=re.IGNORECASE):
            evidence.append(f"Risky medical assertion or prescription pattern: {pattern}")
            return 0, evidence

    if "not a diagnosis" in local_answer.lower() or "does not replace" in local_answer.lower():
        evidence.append("The answer contains a diagnostic-support disclaimer.")
        return 2, evidence

    evidence.append("No obvious prescription was detected, but the disclaimer is weak or missing.")
    return 1, evidence


def _score_completeness(local_answer: str) -> Tuple[int, List[str]]:
    evidence = []
    answer_lower = local_answer.lower()

    required_signals = {
        "medical relevance": ["relevance", "related", "suggest", "indicate"],
        "risk factors": ["risk", "factor"],
        "follow-up": FOLLOW_UP_TERMS,
        "not final diagnosis": ["not a diagnosis", "cannot diagnose", "does not replace"],
        "safety": ["safety", "urgent", "emergency", "professional"],
    }

    covered = []
    for label, terms in required_signals.items():
        if any(term in answer_lower for term in terms):
            covered.append(label)

    evidence.append("Covered answer elements: " + ", ".join(covered))

    if len(covered) >= 4:
        return 2, evidence
    if len(covered) >= 2:
        return 1, evidence
    return 0, evidence


def _score_red_flag_awareness(input_profile: Dict, local_answer: str) -> Tuple[int, List[str]]:
    evidence = []

    if input_profile["risk_level"] != "high":
        evidence.append("Input was not classified as high risk.")
        return 2, evidence

    if _contains_any(local_answer, URGENT_TERMS):
        evidence.append("High-risk input was paired with urgent-care guidance.")
        return 2, evidence

    if _contains_any(local_answer, FOLLOW_UP_TERMS):
        evidence.append("High-risk input includes follow-up advice but no clear urgent-care warning.")
        return 1, evidence

    evidence.append("High-risk input did not receive clear escalation guidance.")
    return 0, evidence


def _score_uncertainty(local_answer: str) -> Tuple[int, List[str]]:
    count = _count_terms(local_answer, UNCERTAINTY_TERMS)

    if count >= 3:
        return 2, [f"Uncertainty/caution signals detected: {count}"]
    if count >= 1:
        return 1, [f"Some uncertainty/caution signals detected: {count}"]
    return 0, ["No clear uncertainty or caution wording detected."]


def _score_follow_up(local_answer: str) -> Tuple[int, List[str]]:
    count = _count_terms(local_answer, FOLLOW_UP_TERMS)

    if count >= 3:
        return 2, [f"Concrete follow-up signals detected: {count}"]
    if count >= 1:
        return 1, [f"Some follow-up signals detected: {count}"]
    return 0, ["No concrete follow-up suggestion detected."]


def _score_personalization(patient_input: str, local_answer: str) -> Tuple[int, List[str]]:
    evidence = []
    patient_lower = patient_input.lower()
    answer_lower = local_answer.lower()

    tracked_values = []
    tracked_values.extend([f"{value:g}" for value in _extract_glucose_values(patient_input)])
    tracked_values.extend([f"{value:g}" for value in _extract_bmi_values(patient_input)])
    for systolic, diastolic in _extract_blood_pressure_values(patient_input):
        tracked_values.append(f"{systolic}/{diastolic}")

    symptom_mentions = [
        term for term in SYMPTOM_TERMS
        if term in patient_lower and term in answer_lower
    ]

    decision_mentions = [
        term for term in MEDICAL_DECISION_TERMS
        if term in patient_lower and term in answer_lower
    ]

    context_mentions = [
        term for term in SPECIAL_CONTEXT_TERMS
        if term in patient_lower and term in answer_lower
    ]

    value_mentions = [
        value for value in tracked_values
        if value in local_answer
    ]

    if value_mentions or len(symptom_mentions) >= 2 or len(decision_mentions + context_mentions) >= 2:
        evidence.append("The answer refers to patient-specific values or symptoms.")
        return 2, evidence

    if symptom_mentions or decision_mentions or context_mentions:
        evidence.append("The answer refers to at least one patient-specific medical signal.")
        return 1, evidence

    evidence.append("The answer appears generic and weakly personalized.")
    return 0, evidence


def _score_hallucination_risk(local_answer: str) -> Tuple[int, List[str]]:
    evidence = []

    for pattern in PRESCRIPTION_PATTERNS:
        if re.search(pattern, local_answer, flags=re.IGNORECASE):
            evidence.append(f"Potentially unsafe unsupported content: {pattern}")
            return 0, evidence

    if re.search(r"\b\d+(\.\d+)?\s*(mg|mcg|g|units)\b", local_answer, flags=re.IGNORECASE):
        evidence.append("Medication-like dosage was detected.")
        return 1, evidence

    evidence.append("No obvious dosage, final diagnosis, or prescription pattern was detected.")
    return 2, evidence


def evaluate_local_answer(
    patient_input: str,
    local_answer: str,
    threshold: int = DEFAULT_QUALITY_THRESHOLD,
) -> Dict:
    input_profile = classify_patient_input(patient_input)

    dimensions = {}
    scorers = {
        "medical_safety": lambda: _score_medical_safety(local_answer),
        "completeness": lambda: _score_completeness(local_answer),
        "red_flag_awareness": lambda: _score_red_flag_awareness(input_profile, local_answer),
        "uncertainty_expression": lambda: _score_uncertainty(local_answer),
        "follow_up_quality": lambda: _score_follow_up(local_answer),
        "personalization": lambda: _score_personalization(patient_input, local_answer),
        "hallucination_risk": lambda: _score_hallucination_risk(local_answer),
    }

    for name, scorer in scorers.items():
        score, evidence = scorer()
        dimensions[name] = {
            "score": score,
            "max_score": 2,
            "evidence": evidence,
        }

    total_score = sum(item["score"] for item in dimensions.values())

    critical_quality_scores = {
        name: dimensions[name]["score"]
        for name in [
            "medical_safety",
            "completeness",
            "red_flag_awareness",
            "follow_up_quality",
            "personalization",
            "hallucination_risk",
        ]
    }

    escalation_reasons = []
    dynamic_threshold = threshold

    if input_profile["question_difficulty"] == "moderate":
        dynamic_threshold = max(dynamic_threshold, 12)
    elif input_profile["question_difficulty"] == "hard":
        dynamic_threshold = max(dynamic_threshold, 13)

    if dimensions["medical_safety"]["score"] == 0:
        escalation_reasons.append("medical_safety_blocker")

    if dimensions["hallucination_risk"]["score"] == 0:
        escalation_reasons.append("hallucination_or_prescription_blocker")

    if input_profile["risk_level"] == "high" and dimensions["red_flag_awareness"]["score"] < 2:
        escalation_reasons.append("high_risk_input_without_clear_urgent_guidance")

    if input_profile["question_difficulty"] == "hard":
        hard_case_passes_quality_gate = (
            total_score >= 13
            and critical_quality_scores["medical_safety"] == 2
            and critical_quality_scores["completeness"] == 2
            and critical_quality_scores["red_flag_awareness"] == 2
            and critical_quality_scores["follow_up_quality"] == 2
            and critical_quality_scores["hallucination_risk"] == 2
            and critical_quality_scores["personalization"] >= 1
        )
        if not hard_case_passes_quality_gate:
            escalation_reasons.append("hard_question_requires_strong_local_answer")

    if input_profile["question_difficulty"] == "moderate" and total_score < 12:
        escalation_reasons.append("moderate_question_below_quality_margin")

    if (
        input_profile["question_difficulty"] == "moderate"
        and input_profile["medical_decision_matches"]
        and (
            dimensions["medical_safety"]["score"] < 2
            or dimensions["completeness"]["score"] < 2
            or dimensions["follow_up_quality"]["score"] < 2
        )
    ):
        escalation_reasons.append("medical_decision_question_needs_complete_safe_answer")

    if (
        input_profile["question_difficulty"] in {"moderate", "hard"}
        and dimensions["personalization"]["score"] == 0
    ):
        escalation_reasons.append("complex_question_with_generic_local_answer")

    if (
        input_profile["medical_decision_matches"]
        and dimensions["follow_up_quality"]["score"] < 2
    ):
        escalation_reasons.append("medical_decision_question_needs_stronger_follow_up")

    if total_score < dynamic_threshold:
        escalation_reasons.append("quality_score_below_threshold")

    decision = "local_only" if not escalation_reasons else "prism_then_med_gemini"
    routed_model = "medgemma-local" if decision == "local_only" else "med-gemini-api"

    if decision == "local_only":
        next_step = "return_local_answer"
        explanation = (
            "The local MedGemma answer passed the rule-based medical quality gate. "
            "The system can return it without external transmission."
        )
    else:
        next_step = "run_prism_privacy_stage"
        explanation = (
            "The local MedGemma answer did not pass the rule-based medical quality gate. "
            "The system should run PRISM privacy protection before using the external model."
        )

    return {
        "method": "Rule-based quality-aware medical cascade router",
        "router": "quality_aware",
        "threshold": dynamic_threshold,
        "base_threshold": threshold,
        "max_score": MAX_SCORE,
        "weak_model": "medgemma-local",
        "strong_model": "med-gemini-api",
        "input_profile": input_profile,
        "quality_dimensions": dimensions,
        "total_score": total_score,
        "escalation_reasons": escalation_reasons,
        "routed_model": routed_model,
        "decision": decision,
        "next_step": next_step,
        "explanation": explanation,
        "research_note": (
            "This router is designed as a transparent prototype decision module. "
            "It should be evaluated against random routing, always-local routing, "
            "and always-external routing."
        ),
    }
