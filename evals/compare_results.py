"""Compare the two most recent runs of each eval suite, case by case.

Run from the repo root:
    python -m evals.compare_results                  # every suite
    python -m evals.compare_results guardrail        # one or more suites
    python -m evals.compare_results --list           # runs available per suite
    python -m evals.compare_results --files OLD NEW  # two specific files

For each suite, the two most recent results files that include it are compared, so
suites can be run separately. Cases are matched by id; a case whose input changed
between the two runs is reported separately, since its result can't be compared.
"""

import argparse
import json
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


# --- Loading runs ------------------------------------------------------------

def resolve_path(name):
    """Accept a file name in evals/results (with or without .json), or any full path."""
    path = Path(name)
    if path.exists():
        return path
    if path.suffix != ".json":
        path = path.with_name(path.name + ".json")
    path = RESULTS_DIR / path.name
    if not path.exists():
        sys.exit(f"Results file not found: {name}")
    return path


def load_results(path):
    """Return the file's metadata and its cases grouped by suite: {suite: {id: case}}."""
    with open(path) as f:
        data = json.load(f)
    suites = {}
    for case in data["cases"]:
        suite = case.get("suite", "query")  # older results files only had query cases
        case_input = case.get("input", case.get("query"))
        suites.setdefault(suite, {})[case["id"]] = {**case, "input": case_input}
    return data, suites


def find_runs():
    """Map each suite to its results files, oldest first: {suite: [(path, data, cases)]}."""
    runs = {}
    for path in sorted(RESULTS_DIR.glob("eval_*.json")):
        data, suites = load_results(path)
        for suite, cases in suites.items():
            runs.setdefault(suite, []).append((path, data, cases))
    return runs


# --- Printing ----------------------------------------------------------------

def describe(data, path):
    info = [path.name]
    if data.get("git_commit"):
        info.append(f"commit {data['git_commit']}" + (" (dirty)" if data.get("git_dirty") else ""))
    if data.get("model"):
        info.append(data["model"])
    if data.get("prompt_sha"):
        info.append(f"prompt {data['prompt_sha']}")
    return " | ".join(info)


def label(case_id, case=None):
    if case and case.get("failed_checks"):
        return f"{case_id}  failed: {', '.join(case['failed_checks'])}"
    return case_id


def print_cases(title, items):
    if items:
        print(f"  {title} ({len(items)})")
        for line in items:
            print(f"    {line}")


def compare_suite(suite, old_run, new_run):
    (old_path, old_data, old), (new_path, new_data, new) = old_run, new_run
    print(f"\n== {suite} ==")
    print(f"  Old: {describe(old_data, old_path)}")
    print(f"  New: {describe(new_data, new_path)}")

    common = sorted(old.keys() & new.keys())
    changed = [k for k in common if old[k]["input"] != new[k]["input"]]
    comparable = [k for k in common if k not in changed]

    old_passed = sum(old[k]["passed"] for k in comparable)
    new_passed = sum(new[k]["passed"] for k in comparable)
    print(f"  Score: {old_passed}/{len(comparable)} -> {new_passed}/{len(comparable)}")

    print_cases("Newly failing", [label(k, new[k]) for k in comparable
                                  if old[k]["passed"] and not new[k]["passed"]])
    print_cases("Newly passing", [label(k) for k in comparable
                                  if not old[k]["passed"] and new[k]["passed"]])
    print_cases("Still failing", [label(k, new[k]) for k in comparable
                                  if not old[k]["passed"] and not new[k]["passed"]])
    print_cases("Input changed, not compared", changed)
    print_cases("Only in old", sorted(old.keys() - new.keys()))
    print_cases("Only in new", sorted(new.keys() - old.keys()))


def list_runs(runs):
    for suite in sorted(runs):
        print(f"{suite}:")
        for path, data, cases in runs[suite]:
            passed = sum(c["passed"] for c in cases.values())
            print(f"  {path.name}  {passed}/{len(cases)}")


# --- Command line ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compare eval runs per suite.")
    parser.add_argument("suites", nargs="*", help="Suites to compare (default: all)")
    parser.add_argument("--list", action="store_true", help="List the runs of each suite")
    parser.add_argument("--files", nargs=2, metavar=("OLD", "NEW"),
                        help="Compare two specific results files instead")
    args = parser.parse_args()

    if args.files:
        old_path, new_path = (resolve_path(f) for f in args.files)
        (old_data, old_suites), (new_data, new_suites) = load_results(old_path), load_results(new_path)
        shared = sorted(old_suites.keys() & new_suites.keys())
        if not shared:
            sys.exit("These two files have no suite in common.")
        for suite in shared:
            compare_suite(suite, (old_path, old_data, old_suites[suite]),
                          (new_path, new_data, new_suites[suite]))
        return

    runs = find_runs()
    if args.list:
        list_runs(runs)
        return

    unknown = [s for s in args.suites if s not in runs]
    if unknown:
        sys.exit(f"No results for: {', '.join(unknown)}. Found: {', '.join(sorted(runs))}")

    for suite in args.suites or sorted(runs):
        if len(runs[suite]) < 2:
            print(f"\n== {suite} ==\n  Only one run so far ({runs[suite][0][0].name}), nothing to compare.")
        else:
            compare_suite(suite, runs[suite][-2], runs[suite][-1])


if __name__ == "__main__":
    main()
