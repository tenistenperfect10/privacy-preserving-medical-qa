import subprocess
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent

FINAL_ANSWER_PATH = PROJECT_ROOT / "outputs" / "final_patient_answer.txt"
BACKEND_LOG_PATH = PROJECT_ROOT / "outputs" / "backend_run_log.txt"


st.set_page_config(
    page_title="Medical Diagnostic Support QA System",
    page_icon="🩺",
    layout="centered",
)


def read_text(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


def clean_patient_visible_answer(answer: str) -> str:
    """
    Remove backend-only technical notes from the patient-facing answer.
    The full technical record still remains in backend output files.
    """
    markers = [
        "Local PRISM reintegration note:",
        "Technical report:",
        "Backend report:",
    ]

    cleaned = answer

    for marker in markers:
        if marker in cleaned:
            cleaned = cleaned.split(marker)[0].strip()

    return cleaned.strip()


def run_backend(patient_input: str):
    command = ["python", "-u", "src/09_patient_qa_system.py"]

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        input=patient_input + "\n",
        text=True,
        capture_output=True,
        timeout=1200,
    )

    log_content = []
    log_content.append("=" * 80)
    log_content.append("Backend Run Log")
    log_content.append("=" * 80)
    log_content.append("Patient input:")
    log_content.append(patient_input)
    log_content.append("\nReturn code:")
    log_content.append(str(result.returncode))
    log_content.append("\nSTDOUT:")
    log_content.append(result.stdout)
    log_content.append("\nSTDERR:")
    log_content.append(result.stderr)
    log_content.append("=" * 80)

    BACKEND_LOG_PATH.parent.mkdir(exist_ok=True)
    BACKEND_LOG_PATH.write_text(
        "\n".join(log_content),
        encoding="utf-8",
    )

    return result


st.title("🩺Medical Diagnostic Support QA System")

st.markdown(
    """
This system provides **preliminary medical diagnostic support** based on your input.

It does **not** provide a final clinical diagnosis and does **not** replace a licensed healthcare professional.
"""
)

patient_input = st.text_area(
    "Please describe your symptoms, measurements, or medical concern:",
    placeholder=(
        "Example: I am 45 years old. My fasting glucose is 150 mg/dL "
        "and BMI is 31. I often feel thirsty and tired. Could this be related to diabetes?"
    ),
    height=180,
)

run_button = st.button("Get diagnostic support")

if run_button:
    if not patient_input.strip():
        st.warning("Please enter your medical concern first.")
    else:
        with st.spinner("Generating diagnostic support..."):
            result = run_backend(patient_input.strip())

        if result.returncode != 0:
            st.error(
                "The system could not generate an answer at this time. "
                "Please try again later."
            )

            # Backend errors are intentionally not shown to the user.
            # They remain available in the server terminal and backend logs.

        else:
            final_answer = read_text(FINAL_ANSWER_PATH)
            patient_visible_answer = clean_patient_visible_answer(final_answer)

            st.subheader("Diagnostic Support Answer")
            st.markdown(patient_visible_answer)

            st.info(
                "This answer is for diagnostic support only. "
                "Please consult a qualified healthcare professional for medical diagnosis or treatment."
            )