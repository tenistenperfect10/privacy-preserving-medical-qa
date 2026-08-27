import json
import os
import subprocess
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path("/home/tianle/Yu/med_project")
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

PATIENT_INPUT_PATH = OUTPUT_DIR / "current_patient_input.txt"
LOCAL_ANSWER_PATH = OUTPUT_DIR / "local_patient_answer.txt"
ROUTING_PATH = OUTPUT_DIR / "routellm_patient_routing.json"
PRISM_PROTECTED_PROMPT_PATH = OUTPUT_DIR / "prism_protected_patient_prompt.txt"
CLOUD_RESPONSE_PATH = OUTPUT_DIR / "med_gemini_cloud_response.txt"

FINAL_ANSWER_PATH = OUTPUT_DIR / "final_patient_answer.txt"
FINAL_REPORT_PATH = OUTPUT_DIR / "final_patient_report.json"
QA_LOG_PATH = OUTPUT_DIR / "patient_qa_log.json"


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


def load_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return path.read_text(encoding="utf-8")


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_patient_input(patient_input: str):
    PATIENT_INPUT_PATH.write_text(patient_input, encoding="utf-8")


def save_local_final_answer():
    local_answer = load_text(LOCAL_ANSWER_PATH)
    routing = load_json(ROUTING_PATH)

    FINAL_ANSWER_PATH.write_text(local_answer, encoding="utf-8")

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

    FINAL_REPORT_PATH.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    return local_answer, report


def append_log(entry: dict):
    logs = []

    if QA_LOG_PATH.exists():
        try:
            logs = json.loads(QA_LOG_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logs = []

    logs.append(entry)

    QA_LOG_PATH.write_text(
        json.dumps(logs, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )


def main():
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

    save_patient_input(patient_input)

    print("\nPatient input saved to:")
    print(PATIENT_INPUT_PATH)

    # Step 1: Local MedGemma first
    run_command(
        ["conda", "run", "-n", "medgemma", "python", "src/04_local_patient_answer.py"],
        "Step 1: Local MedGemma diagnostic-support answer",
    )

    # Step 2: RouteLLM evaluates whether local answer is sufficient
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = env.get("OPENAI_API_KEY", "dummy_key")

    run_command(
        ["conda", "run", "-n", "routellm", "python", "src/05_routellm_patient_router.py"],
        "Step 2: RouteLLM routing decision",
        env=env,
    )

    routing = load_json(ROUTING_PATH)
    decision = routing.get("decision")

    print("\nRouteLLM decision:")
    print(json.dumps(routing, indent=4, ensure_ascii=False))

    # Step 3A: If local answer is enough, return it directly
    if decision == "local_only":
        print("\nRouteLLM decided that the local answer is sufficient.")
        print("Returning local MedGemma answer directly.")

        final_answer, report = save_local_final_answer()

    # Step 3B: If strong model is needed, activate PRISM and external model path
    elif decision == "prism_then_med_gemini":
        print("\nRouteLLM decided that the strong external model is needed.")
        print("Activating PRISM privacy protection before external transmission.")

        run_command(
            ["conda", "run", "-n", "prism310", "python", "src/06_prism_patient_privacy_stage.py"],
            "Step 3: PRISM privacy protection",
        )

        run_command(
            ["conda", "run", "-n", "base", "python", "src/07_med_gemini_stage.py"],
            "Step 4: External Med-Gemini stage",
        )

        run_command(
            ["conda", "run", "-n", "base", "python", "src/08_prism_reintegration_stage.py"],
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


if __name__ == "__main__":
    main()