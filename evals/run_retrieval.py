"""Retrieval eval (Track A, 3a): Recall@K and K for 90% recall, on SIGIR patients.

evaluate_retrieval() is the pure part: rankings and qrels in, metrics out, no models.
run() loads the data, runs the retrievers and saves the results. No LLM calls, so no API cost;
the first MedCPT run encodes all trials on the CPU (minutes), then uses the cache.

Run from the repo root:
    python -m evals.run_retrieval                           # dev split, BM25 + MedCPT
    python -m evals.run_retrieval --retrievers bm25         # one retriever
    python -m evals.run_retrieval --split test --c 60
    python -m evals.run_retrieval --query keywords          # LLM keywords (paid on first run, then cached)
    python -m evals.run_retrieval --filter-demographics     # drop trials outside the patient's age/sex
"""

import argparse
import statistics
import time

from config import KEYWORD_MODEL, RETRIEVE_N, RRF_C, get_usage_tracker
from data_loader import (filter_by_demographics, load_demographics, load_patients, load_qrels,
                         load_trials, patient_split)
from evals.common import get_run_metadata, save_results
from evals.metrics import k_for_recall, mean_over_patients, recall_at_k
from utils.logger import setup_logging

RECALL_KS = [10, 20, 50, 100, 200, 500]


def evaluate_retrieval(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    ks: list[int] = RECALL_KS,
    target: float = 0.9,
    min_label: int = 1,
) -> dict:
    """Recall@K for each K and K-for-target-recall, per patient and averaged.

    rankings: patient id -> trial ids, best first (the full ranking, unjudged trials included).
    qrels:    patient id -> trial id -> label.

    Patients with no relevant trials are skipped and listed. For K-for-recall, a patient whose
    ranking never reaches the target counts as infinitely far (so the median stays honest) and
    is listed in "not_reached".
    """
    per_patient = {}
    for pid, ranking in rankings.items():
        patient_qrels = qrels.get(pid, {})
        per_patient[pid] = {
            **{f"recall@{k}": recall_at_k(ranking, patient_qrels, k, min_label) for k in ks},
            "k_for_recall": k_for_recall(ranking, patient_qrels, target, min_label),
        }

    summary = {}
    skipped: list[str] = []
    for k in ks:
        summary[f"recall@{k}"], skipped = mean_over_patients(
            {pid: m[f"recall@{k}"] for pid, m in per_patient.items()}
        )

    # Patients with something to find: k_for_recall None means the ranking ended first
    evaluable = [pid for pid in per_patient if pid not in skipped]
    not_reached = [pid for pid in evaluable if per_patient[pid]["k_for_recall"] is None]
    ks_needed = [per_patient[pid]["k_for_recall"] or float("inf") for pid in evaluable]
    median_k = statistics.median(ks_needed) if ks_needed else None

    summary["k_for_recall"] = {
        "target": target,
        "median": None if median_k == float("inf") else median_k,
        "not_reached": not_reached,
    }

    return {
        "n_patients": len(evaluable),
        "skipped": skipped,
        "summary": summary,
        "per_patient": per_patient,
    }


# --- Runner ------------------------------------------------------------------

def build_retrievers(names: list[str], trials) -> list:
    """Build the named retrievers. Imported here, so the tests above don't load torch."""
    from retrieval import BM25Retriever, MedCPTRetriever

    classes = {"bm25": BM25Retriever, "medcpt": MedCPTRetriever}
    return [classes[name](trials) for name in names]


def select_patients(split: str) -> list[str]:
    dev, test = patient_split()
    return {"dev": dev, "test": test, "all": dev + test}[split]


QUERY_TYPES = ["raw_note", "keywords", "summary"]


def build_queries(query: str, notes: dict[str, str], keyword_model: str) -> dict[str, list[str]]:
    """The list of queries per patient that retrieve() searches and fuses.

    raw_note: the note itself. keywords: the LLM's ranked keywords (fused with weight 1/(i+1)).
    summary: the LLM's 2-3 sentence summary. The LLM is only called for patients not cached yet.
    """
    if query == "raw_note":
        return {pid: [note] for pid, note in notes.items()}

    from keywords import get_cached_keywords

    extracted = get_cached_keywords(notes, keyword_model)
    if query == "keywords":
        return {pid: kw.keywords for pid, kw in extracted.items()}
    return {pid: [kw.summary] for pid, kw in extracted.items()}


def run(split: str, retriever_names: list[str], n: int, c: int, query: str = "raw_note",
        keyword_model: str = KEYWORD_MODEL, filter_demographics: bool = False) -> dict:
    from retrieval import retrieve

    trials = load_trials()
    patients = load_patients()
    qrels = load_qrels()
    patient_ids = select_patients(split)

    # Only the split's patients, so keyword extraction never pays for patients we don't evaluate
    queries = build_queries(query, {pid: patients[pid] for pid in patient_ids}, keyword_model)

    print(f"Building retrievers: {', '.join(retriever_names)}")
    retrievers = build_retrievers(retriever_names, trials)

    # k = all trials, so K-for-90% isn't cut short
    rankings = {}
    start = time.time()
    for i, pid in enumerate(patient_ids, start=1):
        fused = retrieve(queries[pid], retrievers, n=n, k=len(trials), c=c)
        rankings[pid] = [tid for tid, _ in fused]
        print(f"retrieved {i}/{len(patient_ids)}", end="\r")
    print(f"Retrieved {len(patient_ids)} patients in {time.time() - start:.0f}s")

    # Age and sex come from the same LLM extraction as the keywords (cached; paid on first run)
    if filter_demographics:
        from keywords import get_cached_keywords

        extracted = get_cached_keywords({pid: patients[pid] for pid in patient_ids}, keyword_model)
        demographics = load_demographics()
        rankings = {
            pid: filter_by_demographics(ranking, demographics,
                                        extracted[pid].age_years, extracted[pid].sex)
            for pid, ranking in rankings.items()
        }

    result = evaluate_retrieval(rankings, qrels)
    median_k = result["summary"]["k_for_recall"]["median"]
    result["summary"]["k_for_recall"]["median_share_of_corpus"] = (
        median_k / len(trials) if median_k is not None else None
    )

    return {
        **get_run_metadata(),
        "split": split,
        "query": query,
        "keyword_model": keyword_model if query != "raw_note" or filter_demographics else None,
        "filter_demographics": filter_demographics,
        "mean_queries_per_patient": sum(len(q) for q in queries.values()) / len(queries),
        "retrievers": retriever_names,
        "n": n,
        "c": c,
        "n_trials": len(trials),
        "medcpt_query_max_tokens": 64 if "medcpt" in retriever_names else None,
        **result,
    }


def print_summary(results: dict):
    summary = results["summary"]
    filtered = " + age/sex filter" if results["filter_demographics"] else ""
    print(f"\n== Retrieval: {results['query']}{filtered} with {', '.join(results['retrievers'])} "
          f"on {results['split']} "
          f"({results['n_patients']} patients, {len(results['skipped'])} skipped) ==")
    for key, value in summary.items():
        if key.startswith("recall@"):
            print(f"{key:>11}: {value:.3f}")
    kfr = summary["k_for_recall"]
    share = kfr["median_share_of_corpus"]
    print(f"median K for {kfr['target']:.0%} recall: {kfr['median']}"
          + (f" ({share:.1%} of trials)" if share is not None else ""))
    print(f"never reach {kfr['target']:.0%}: {len(kfr['not_reached'])} patients")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrieval eval on SIGIR (Recall@K).")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--retrievers", default="bm25,medcpt",
                        help="Comma-separated: bm25, medcpt")
    parser.add_argument("--n", type=int, default=RETRIEVE_N, help="Trials per ranked list")
    parser.add_argument("--c", type=int, default=RRF_C, help="RRF constant")
    parser.add_argument("--query", choices=QUERY_TYPES, default="raw_note",
                        help="What to search with (keywords/summary call the LLM if not cached)")
    parser.add_argument("--keyword-model", default=KEYWORD_MODEL)
    parser.add_argument("--filter-demographics", action="store_true",
                        help="Drop trials outside the patient's age/sex (extracts them with the LLM)")
    args = parser.parse_args()

    names = [name.strip() for name in args.retrievers.split(",")]
    unknown = set(names) - {"bm25", "medcpt"}
    if unknown:
        parser.error(f"unknown retriever(s): {', '.join(sorted(unknown))}")

    setup_logging()
    results = run(args.split, names, args.n, args.c, args.query, args.keyword_model,
                  args.filter_demographics)
    print_summary(results)
    save_results({**results, "llm": get_usage_tracker().summary()}, prefix="retrieval")
