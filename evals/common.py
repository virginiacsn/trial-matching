"""Helpers shared by every eval runner: run metadata, saving results and the run journal.

Kept free of project imports, so the Track A runners can use it without loading the agent.
Each runner adds its own metadata (models, prompt, retrieval config) to the base.
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVALS_DIR / "results"
PACKAGE_DIR = EVALS_DIR.parent
# Same as config.LOG_DIR, without importing config (no project imports here)
LOG_DIR = PACKAGE_DIR / "logs"
RUN_JOURNAL = LOG_DIR / "runs.jsonl"
# The journal is a quick view of what ran; settings and metrics stay in the results file
JOURNAL_KEYS = ("git_commit", "git_dirty", "split", "query", "llm")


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


def save_results(results: dict, prefix: str = "eval") -> Path:
    """Save a run to evals/results/<prefix>_<date>_<time>.json and add it to the run journal.

    The app suites use "eval" (read by compare_results.py); Track A runners pass their own prefix.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{prefix}_{datetime.now():%Y-%m-%d_%H%M%S}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {path}")
    log_run(results, path)
    return path


def get_command() -> str:
    """The command line of this run, with the script path relative to the repo when possible."""
    script = Path(sys.argv[0]).resolve()
    if script.is_relative_to(PACKAGE_DIR):
        script = script.relative_to(PACKAGE_DIR)
    return " ".join(["python", str(script), *sys.argv[1:]])


def log_run(results: dict, results_path: Path, journal: Path | None = None) -> dict:
    """Append one line to logs/runs.jsonl: time, command, results file, commit, split, query
    and LLM usage (calls, tokens and cost per model; empty if the run made no LLM calls).

    Only the JOURNAL_KEYS present in results are copied (the app suites have no split or
    query); everything else is in the results file. Returns the entry written.
    """
    journal = journal or RUN_JOURNAL
    if results_path.is_relative_to(PACKAGE_DIR):
        results_path = results_path.relative_to(PACKAGE_DIR)
    entry = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "command": get_command(),
        "results_file": str(results_path),
        **{key: results[key] for key in JOURNAL_KEYS if key in results},
    }
    journal.parent.mkdir(parents=True, exist_ok=True)
    with open(journal, "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")
    return entry
