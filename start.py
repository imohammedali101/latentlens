"""One command to open the app:  python start.py"""
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEEDED = ["torch", "torchvision", "numpy", "matplotlib", "tqdm", "streamlit"]


def missing(modules=NEEDED):
    return [m for m in modules if importlib.util.find_spec(m) is None]


def has_models():
    return any(ROOT.glob("artifacts/checkpoints/*.pt")) or any(ROOT.glob("artifacts/quick/checkpoints/*.pt"))


def commands(have_models):
    run = [] if have_models else [[sys.executable, "run_all.py", "--quick"]]
    return run + [[sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "main.py")]]


def main():
    gone = missing()
    if gone:
        sys.exit(f"Missing: {', '.join(gone)}\nInstall with:  {sys.executable} -m pip install -r requirements.txt")
    steps = commands(has_models())
    if len(steps) > 1:
        print("No trained models yet. Training small ones first (quick mode).", flush=True)
    try:
        for command in steps:
            subprocess.run(command, cwd=ROOT, check=True)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
