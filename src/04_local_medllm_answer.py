from pathlib import Path

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText


PROJECT_ROOT = Path("/home/tianle/Yu/med_project")

PATIENT_INPUT_PATH = PROJECT_ROOT / "outputs" / "current_patient_input.txt"
LOCAL_ANSWER_PATH = PROJECT_ROOT / "outputs" / "local_patient_answer.txt"
LOCAL_PROMPT_PATH = PROJECT_ROOT / "outputs" / "local_patient_prompt.txt"

MODEL_ID = "google/medgemma-4b-it"


def load_patient_input() -> str:
    if not PATIENT_INPUT_PATH.exists():
        raise FileNotFoundError(f"Patient input not found: {PATIENT_INPUT_PATH}")
    return PATIENT_INPUT_PATH.read_text(encoding="utf-8")


def build_messages(patient_input: str):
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

    LOCAL_PROMPT_PATH.write_text(user_prompt, encoding="utf-8")

    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt}],
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": user_prompt}],
        },
    ]


def main():
    print("Loading patient input...")
    patient_input = load_patient_input()

    print("Loading local MedGemma model...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    messages = build_messages(patient_input)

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

    LOCAL_ANSWER_PATH.parent.mkdir(exist_ok=True)
    LOCAL_ANSWER_PATH.write_text(answer, encoding="utf-8")

    print("Local MedGemma answer saved to:")
    print(LOCAL_ANSWER_PATH)
    print("\nLocal answer preview:")
    print(answer[:1200])


if __name__ == "__main__":
    main()