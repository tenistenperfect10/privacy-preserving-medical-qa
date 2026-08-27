import os
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_PATH = PROJECT_ROOT / "frontend.py"
ENV_PATH = PROJECT_ROOT / ".env"


def check_file_exists(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")


def main():
    print("=" * 80)
    print("Starting Privacy-Preserving Medical QA System")
    print("=" * 80)

    check_file_exists(FRONTEND_PATH, "Frontend file")

    if ENV_PATH.exists():
        print(f".env file found: {ENV_PATH}")
    else:
        print("Warning: .env file not found.")
        print("If Gemini API is needed, please create .env first.")

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nStarting Streamlit frontend...")
    print("If VS Code asks to open or forward port 8501, please allow it.")
    print("=" * 80)

    command = [
        "streamlit",
        "run",
        str(FRONTEND_PATH),
        "--server.port",
        "8501",
        "--server.address",
        "0.0.0.0",
    ]

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=os.environ.copy(),
    )


if __name__ == "__main__":
    main()