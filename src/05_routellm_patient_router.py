import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path("/home/tianle/Yu")
ROUTELLM_PATH = PROJECT_ROOT / "RouteLLM"
sys.path.append(str(ROUTELLM_PATH))

# RouteLLM imports OpenAI client internally.
# For local routing test, dummy key is enough if no real OpenAI call is made.
if "OPENAI_API_KEY" not in os.environ:
    os.environ["OPENAI_API_KEY"] = "dummy_key"

PATIENT_INPUT_PATH = PROJECT_ROOT / "outputs" / "current_patient_input.txt"
LOCAL_ANSWER_PATH = PROJECT_ROOT / "outputs" / "local_patient_answer.txt"
ROUTING_PATH = PROJECT_ROOT / "outputs" / "routellm_patient_routing.json"
ROUTING_PROMPT_PATH = PROJECT_ROOT / "outputs" / "routellm_patient_prompt.txt"


def load_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return path.read_text(encoding="utf-8")


def build_routing_prompt(patient_input: str, local_answer: str) -> str:
    prompt = f"""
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

    ROUTING_PROMPT_PATH.write_text(prompt, encoding="utf-8")
    return prompt


def main():
    print("Loading patient input and local answer...")
    patient_input = load_text(PATIENT_INPUT_PATH)
    local_answer = load_text(LOCAL_ANSWER_PATH)

    routing_prompt = build_routing_prompt(patient_input, local_answer)

    router_name = os.environ.get("ROUTELLM_ROUTER", "quality_aware")

    if router_name in {"quality", "quality_aware", "medical_quality"}:
        from medical_cascade_decision_module import evaluate_local_answer

        quality_threshold = int(os.environ.get("QUALITY_ROUTER_THRESHOLD", "10"))

        print(
            "Running rule-based quality-aware medical router "
            f"with threshold={quality_threshold}..."
        )

        result = evaluate_local_answer(
            patient_input=patient_input,
            local_answer=local_answer,
            threshold=quality_threshold,
        )

        ROUTING_PATH.write_text(
            json.dumps(result, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )

        print("Quality-aware routing completed.")
        print("Routed model:", result["routed_model"])
        print("Decision:", result["decision"])
        print("Total score:", result["total_score"], "/", result["max_score"])
        print("Escalation reasons:", result["escalation_reasons"])
        print("Saved to:", ROUTING_PATH)
        return

    print("Initializing official RouteLLM Controller...")
    from routellm.controller import Controller

    controller = Controller(
    routers=["mf"],
    strong_model="med-gemini-api",
    weak_model="medgemma-local",
)

    router_name = "mf"
    threshold = 0.5

    print("Running RouteLLM routing...")
    routed_model = controller.route(
        prompt=routing_prompt,
        router=router_name,
        threshold=threshold,
    )

    if routed_model == "medgemma-local":
        decision = "local_only"
        explanation = (
            "RouteLLM selected the local MedGemma answer. "
            "The system will directly return the local answer without external transmission."
        )
        next_step = "return_local_answer"
    else:
        decision = "prism_then_med_gemini"
        explanation = (
            "RouteLLM selected the external strong model. "
            "The system must first run PRISM privacy protection before sending anything externally."
        )
        next_step = "run_prism_privacy_stage"

    result = {
        "method": "Official RouteLLM Controller.route",
        "router": router_name,
        "threshold": threshold,
        "weak_model": "medgemma-local",
        "strong_model": "med-gemini-api",
        "routed_model": routed_model,
        "decision": decision,
        "next_step": next_step,
        "explanation": explanation,
    }

    ROUTING_PATH.write_text(
        json.dumps(result, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("RouteLLM routing completed.")
    print("Routed model:", routed_model)
    print("Decision:", decision)
    print("Saved to:", ROUTING_PATH)


if __name__ == "__main__":
    main()
