"""Helpers shared by every eval runner: run metadata and saving results.

Kept free of project imports, so the Track A runners can use it without loading the agent.
Each runner adds its own metadata (models, prompt, retrieval config) to the base.
"""

import json
import subprocess
from datetime import datetime
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVALS_DIR / "results"
PACKAGE_DIR = EVALS_DIR.parent


# --- Run metadata and saving -------------------------------------------------

def git(*args):
    """Run a git command in the repo; return its output, or None if git fails."""
    try:
        return subprocess.run(["git", *args], cwd=PACKAGE_DIR, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def get_run_metadata() -> dict:
    """What every run records: when, and which code version. Runners add their own fields."""
    # Dirty = uncommitted changes in this package; saved results files don't count
    status = git("status", "--porcelain", "--", ".", ":(exclude)evals/results")
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
    }


def save_results(results: dict, prefix: str = "eval"):
    """Save a run to evals/results/<prefix>_<date>_<time>.json.

    The app suites use "eval" (read by compare_results.py); Track A runners pass their own prefix.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{prefix}_{datetime.now():%Y-%m-%d_%H%M%S}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {path}")
