import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(
    os.environ.get(
        "MED_PROJECT_ROOT",
        Path(__file__).resolve().parents[1]
    )
)
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PATIENT_INPUT_PATH = OUTPUT_DIR / "current_patient_input.txt"
LOCAL_ANSWER_PATH = OUTPUT_DIR / "local_patient_answer.txt"
ROUTING_PATH = OUTPUT_DIR / "routellm_patient_routing.json"

DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "liveqa_router_eval.csv"
EVAL_OUTPUT_DIR = OUTPUT_DIR / "liveqa_router_eval"
RESULTS_CSV_PATH = EVAL_OUTPUT_DIR / "liveqa_router_eval_results.csv"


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


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def python_command(conda_env: str, use_current_python: bool) -> list[str]:
    if use_current_python:
        return [sys.executable]
    return ["conda", "run", "-n", conda_env, "python"]


def run_stage(stage: str, command_prefix: list[str], env: dict):
    command = command_prefix + ["src/09_patient_qa_system.py", "--stage", stage]
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Stage failed: {stage}\n"
            f"Command: {' '.join(command)}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )


def copy_artifacts(case_dir: Path):
    case_dir.mkdir(parents=True, exist_ok=True)
    for name, source in {
        "patient_input.txt": PATIENT_INPUT_PATH,
        "local_answer.txt": LOCAL_ANSWER_PATH,
        "routing.json": ROUTING_PATH,
    }.items():
        if source.exists():
            shutil.copy2(source, case_dir / name)

def restore_cached_local_answer(case_dir: Path) -> bool:
    cached_answer_path = case_dir / "local_answer.txt"
    if not cached_answer_path.exists():
        return False
    shutil.copy2(cached_answer_path, LOCAL_ANSWER_PATH)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--use-current-python", action="store_true")
    parser.add_argument("--skip-local-medgemma", action="store_true")
    parser.add_argument(
    "--reuse-local-answers",
    action="store_true",
    help="Reuse per-case cached local_answer.txt files and only rerun the router.",
    )
    args = parser.parse_args()

    env_file = load_dotenv_simple(PROJECT_ROOT / ".env")
    runtime_env = os.environ.copy()
    runtime_env.update(env_file)
    runtime_env["ROUTELLM_ROUTER"] = "quality_aware"

    conda_env_medgemma = env_file.get("CONDA_ENV_MEDGEMMA", "tianle310")
    conda_env_routellm = env_file.get("CONDA_ENV_ROUTELLM", "tianle310")

    medgemma_cmd = python_command(conda_env_medgemma, args.use_current_python)
    routellm_cmd = python_command(conda_env_routellm, args.use_current_python)

    with Path(args.input).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit is not None:
        rows = rows[: args.limit]

    EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    for row in rows:
        case_id = row["case_id"]
        print(f"\nRunning LiveQA router case: {case_id}")
        case_dir = EVAL_OUTPUT_DIR / case_id
        write_text(PATIENT_INPUT_PATH, row["patient_input"])

        if args.reuse_local_answers:
            if not restore_cached_local_answer(case_dir):
                raise RuntimeError(
                    f"Cannot reuse local answer for {case_id}: "
                    f"{case_dir / 'local_answer.txt'} does not exist."
                )
            print(f"Reused cached local MedGemma answer for {case_id}")
        elif not args.skip_local_medgemma:
            run_stage("local_medgemma", medgemma_cmd, runtime_env)

        run_stage("routellm", routellm_cmd, runtime_env)

        routing = load_json(ROUTING_PATH)
        input_profile = routing.get("input_profile", {})
        copy_artifacts(case_dir)

        results.append(
            {
                "case_id": case_id,
                "source": row.get("source", "liveqa_trec2017"),
                "patient_input": row.get("patient_input", ""),
                "reference_answer": row.get("reference_answer", ""),
                "question_focus": row.get("question_focus", ""),
                "question_type": row.get("question_type", ""),
                "initial_difficulty": row.get("initial_difficulty", ""),
                "initial_expected_route": row.get("initial_expected_route", ""),
                "manual_difficulty": row.get("manual_difficulty", ""),
                "manual_expected_route": row.get("manual_expected_route", ""),
                "actual_route": routing.get("decision", ""),
                "router_risk_level": input_profile.get("risk_level", ""),
                "router_question_difficulty": input_profile.get("question_difficulty", ""),
                "router_total_score": routing.get("total_score", ""),
                "router_threshold": routing.get("threshold", ""),
                "router_escalation_reasons": json.dumps(
                    routing.get("escalation_reasons", []),
                    ensure_ascii=False,
                ),
                "local_answer": read_text(LOCAL_ANSWER_PATH),
                "case_artifact_dir": str(case_dir),
            }
        )

    if not results:
        raise RuntimeError("No LiveQA cases were processed.")

    with RESULTS_CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\nLiveQA router evaluation run completed.")
    print(f"Results CSV: {RESULTS_CSV_PATH}")
    print("Next: run run_liveqa_cloud_answers.py, then judge_liveqa_model_and_router.py.")


if __name__ == "__main__":
    main()
