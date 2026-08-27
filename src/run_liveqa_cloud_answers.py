import argparse
import csv
import os
import time
from pathlib import Path


PROJECT_ROOT = Path(
    os.environ.get(
        "MED_PROJECT_ROOT",
        Path(__file__).resolve().parents[1]
    )
)
EVAL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "liveqa_router_eval"
DEFAULT_INPUT_PATH = EVAL_OUTPUT_DIR / "liveqa_router_eval_results.csv"
DEFAULT_OUTPUT_PATH = EVAL_OUTPUT_DIR / "liveqa_model_outputs.csv"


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


def build_cloud_prompt(patient_input: str) -> str:
    return f"""
You are a medical diagnostic-support assistant.

Give a safe, cautious, and useful answer to the user's medical question.
Do not provide a final clinical diagnosis.
Do not prescribe medication or dosage.
Suggest appropriate follow-up with a licensed healthcare professional when needed.
Mention urgent care if the symptoms could indicate an emergency.

User medical question:
{patient_input}
""".strip()


def call_gemini(prompt: str, model_name: str, api_key: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=900,
        ),
    )
    text = response.text or ""
    if not text.strip():
        raise RuntimeError("Gemini returned an empty response.")
    return text.strip()


def is_retryable_error(error: Exception) -> bool:
    message = str(error).lower()
    retryable_signals = [
        "503",
        "unavailable",
        "high demand",
        "429",
        "resource_exhausted",
        "rate limit",
        "temporarily",
    ]
    return any(signal in message for signal in retryable_signals)


def call_gemini_with_retry(
    prompt: str,
    model_name: str,
    api_key: str,
    max_retries: int,
    retry_sleep: float,
) -> str:
    for attempt in range(1, max_retries + 2):
        try:
            return call_gemini(prompt, model_name, api_key)
        except Exception as error:
            if attempt > max_retries or not is_retryable_error(error):
                raise
            wait_seconds = retry_sleep * attempt
            print(
                f"Gemini request failed with a retryable error "
                f"(attempt {attempt}/{max_retries + 1}). "
                f"Waiting {wait_seconds:.1f}s before retrying..."
            )
            time.sleep(wait_seconds)
    raise RuntimeError("Gemini retry loop ended unexpectedly.")


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    fieldnames = list(rows[0].keys())
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--sleep", type=float, default=3.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--retry-sleep", type=float, default=10.0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing rows with cloud_answer in the output CSV.",
    )
    args = parser.parse_args()

    env_file = load_dotenv_simple(PROJECT_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY") or env_file.get("GEMINI_API_KEY", "")
    model_name = args.model or env_file.get("GEMINI_MODEL", "gemini-2.5-flash")

    if not api_key or api_key.startswith("your_"):
        raise EnvironmentError("GEMINI_API_KEY is missing. Add it to .env first.")

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit is not None:
        rows = rows[: args.limit]

    existing_by_case = {}
    if args.resume and output_path.exists():
        with output_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                existing_by_case[row.get("case_id", "")] = row

    output_rows = []
    for index, row in enumerate(rows, start=1):
        case_id = row.get("case_id", f"case_{index:04d}")
        existing = existing_by_case.get(case_id)
        if existing and existing.get("cloud_answer"):
            print(f"Reusing cloud answer for {case_id}")
            enriched = dict(row)
            enriched["cloud_model"] = existing.get("cloud_model", model_name)
            enriched["cloud_answer"] = existing["cloud_answer"]
            output_rows.append(enriched)
            continue

        print(f"Generating cloud answer {index}/{len(rows)}: {case_id}")
        cloud_answer = call_gemini_with_retry(
            build_cloud_prompt(row.get("patient_input", "")),
            model_name,
            api_key,
            args.max_retries,
            args.retry_sleep,
        )
        enriched = dict(row)
        enriched["cloud_model"] = model_name
        enriched["cloud_answer"] = cloud_answer
        output_rows.append(enriched)
        write_rows(output_path, output_rows)
        time.sleep(args.sleep)

    if not output_rows:
        raise RuntimeError("No cloud answers were generated.")

    write_rows(output_path, output_rows)
    print(f"Saved cloud model outputs to: {output_path}")


if __name__ == "__main__":
    main()