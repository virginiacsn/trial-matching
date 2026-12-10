"""End-to-end ranking eval (Track A, 3c): nDCG@10, P@10 and MRR on SIGIR patients.

evaluate_ranking() is the pure part: final rankings and qrels in, metrics out, no models.
run() goes keywords -> retrieval -> criterion matching on the top K -> rank_trials, and
evaluates both the final ranking and the retrieval-only ranking (the baseline), on the full
qrels and on qrels without the trials the patient is outside of by age or sex (see 3a).

Criterion matching calls the LLM (paid). Answers are cached per model, so a larger K only
pays for the extra trials, and a crashed run resumes. Before any call, the run stops if the
uncached calls could exceed --max-calls.

Run from the repo root:
    python -m evals.run_ranking --k 10                      # dev split, Haiku
    python -m evals.run_ranking --k 20 --max-calls 1000
"""

import argparse
import sys
import time

from config import (
    CRITERIA_MODEL,
    KEYWORD_MODEL,
    RETRIEVE_N,
    RRF_C,
    get_llm,
    get_usage_tracker,
)
from data_loader import (
    filter_by_demographics,
    load_demographics,
    load_patients,
    load_qrels,
    load_trials,
)
from evals.common import get_run_metadata, save_results
from evals.metrics import (
    judged_only,
    mean_over_patients,
    ndcg_at_k,
    precision_at_k,
    reciprocal_rank,
)
from evals.run_retrieval import build_queries, build_retrievers, select_patients
from utils.logger import setup_logging

METRIC_K = 10
TOP_K = 10            # trials sent to criterion matching per patient
MAX_CALLS = 500       # stop before starting if more uncached LLM calls than this could be made


def evaluate_ranking(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    k: int = METRIC_K,
) -> dict:
    """nDCG@k, P@k and reciprocal rank per patient and averaged, on judged trials only.

    rankings: patient id -> trial ids in final order (rank_trials output, unjudged included).
    qrels:    patient id -> trial id -> label (0/1/2).

    As TrialGPT does, unjudged trials (not in qrels) are dropped before the metrics, so the
    top k is made of judged trials. The share of the original top k that was unjudged is
    reported per patient and averaged, to show how much that drop changes. Patients with no
    relevant trials are skipped and listed.
    """
    per_patient = {}
    for pid, ranking in rankings.items():
        patient_qrels = qrels.get(pid, {})
        judged = judged_only(ranking, patient_qrels)
        top = ranking[:k]
        per_patient[pid] = {
            f"ndcg@{k}": ndcg_at_k(judged, patient_qrels, k),
            f"p@{k}": precision_at_k(judged, patient_qrels, k),
            "rr": reciprocal_rank(judged, patient_qrels),
            # Before judged_only: afterwards the top k has no unjudged trials by construction
            f"unjudged_share@{k}": (
                sum(tid not in patient_qrels for tid in top) / len(top) if top else 0.0
            ),
        }

    summary = {}
    skipped: list[str] = []
    for metric in (f"ndcg@{k}", f"p@{k}", "rr"):
        summary[metric], skipped = mean_over_patients(
            {pid: m[metric] for pid, m in per_patient.items()}
        )
    summary["mrr"] = summary.pop("rr")

    # Unjudged share over the same patients as the metrics, so the numbers line up
    evaluable = [pid for pid in per_patient if pid not in skipped]
    shares = [per_patient[pid][f"unjudged_share@{k}"] for pid in evaluable]
    summary[f"unjudged_share@{k}"] = sum(shares) / len(shares) if shares else None

    return {
        "n_patients": len(evaluable),
        "skipped": skipped,
        "summary": summary,
        "per_patient": per_patient,
    }


def remove_out_of_range(
    qrels: dict[str, dict[str, int]],
    demographics: dict,
    patient_demographics: dict[str, tuple[float | None, str | None]],
) -> tuple[dict[str, dict[str, int]], int]:
    """Qrels without the trials each patient is outside of by age or sex.

    Those pairs are removed, not set to 0: they are left unscored rather than called not
    relevant, so they also leave the ideal ranking in nDCG. Returns the new qrels and the
    number of pairs removed.
    """
    adjusted, removed = {}, 0
    for pid, labels in qrels.items():
        age, sex = patient_demographics.get(pid, (None, None))
        kept = set(filter_by_demographics(list(labels), demographics, age, sex))
        adjusted[pid] = {tid: label for tid, label in labels.items() if tid in kept}
        removed += len(labels) - len(kept)
    return adjusted, removed


# --- Runner ------------------------------------------------------------------

def run(split: str, k: int, retriever_names: list[str], n: int, c: int, keyword_model: str,
        criteria_model: str, max_calls: int, max_workers: int) -> dict:
    from eligibility import estimate_calls, match_trials, rank_trials
    from keywords import get_cached_keywords
    from retrieval import retrieve

    trials = load_trials()
    patients = load_patients()
    qrels = load_qrels()
    patient_ids = select_patients(split)
    notes = {pid: patients[pid] for pid in patient_ids}
    qrels = {pid: qrels.get(pid, {}) for pid in patient_ids}

    # Keywords, age and sex come from one cached LLM call (paid only for new patients)
    queries = build_queries("keywords", notes, keyword_model)
    extracted = get_cached_keywords(notes, keyword_model)

    print(f"Building retrievers: {', '.join(retriever_names)}")
    retrievers = build_retrievers(retriever_names, trials)
    retrieved = {}
    for i, pid in enumerate(patient_ids, start=1):
        fused = retrieve(queries[pid], retrievers, n=n, k=len(trials), c=c)
        retrieved[pid] = [tid for tid, _ in fused]
        print(f"retrieved {i}/{len(patient_ids)}", end="\r")
    print(f"Retrieved {len(patient_ids)} patients")

    # Spending guard: count uncached calls before making any
    planned = sum(estimate_calls(notes[pid], trials[tid], criteria_model)
                  for pid in patient_ids for tid in retrieved[pid][:k])
    print(f"Criterion matching: up to {planned} uncached LLM calls ({criteria_model}, K={k})")
    if planned > max_calls:
        sys.exit(f"Stopping: {planned} calls is over --max-calls {max_calls}. "
                 f"Rerun with --max-calls {planned} to go ahead.")

    llm = get_llm(criteria_model)
    final, scores = {}, {}
    start = time.time()
    for i, pid in enumerate(patient_ids, start=1):
        top = [trials[tid] for tid in retrieved[pid][:k]]
        patient_scores = match_trials(notes[pid], top, llm, cache_model=criteria_model,
                                      max_workers=max_workers)
        final[pid] = rank_trials(retrieved[pid], patient_scores)
        scores[pid] = [s.model_dump(exclude={"inclusion", "exclusion"}) for s in patient_scores]
        print(f"matched {i}/{len(patient_ids)} ({time.time() - start:.0f}s)", end="\r")
    print(f"Matched {len(patient_ids)} patients in {time.time() - start:.0f}s")

    adjusted_qrels, n_removed = remove_out_of_range(
        qrels, load_demographics(),
        {pid: (extracted[pid].age_years, extracted[pid].sex) for pid in patient_ids},
    )

    all_scores = [s for patient_scores in scores.values() for s in patient_scores]
    return {
        **get_run_metadata(),
        "split": split,
        "query": "keywords",
        "k": k,
        "keyword_model": keyword_model,
        "criteria_model": criteria_model,
        "retrievers": retriever_names,
        "n": n,
        "c": c,
        "planned_calls": planned,
        "eligible_share_of_top_k": (sum(s["decision"] == "eligible" for s in all_scores)
                                    / len(all_scores) if all_scores else None),
        "out_of_range_pairs_removed": n_removed,
        "evaluations": {
            "final": evaluate_ranking(final, qrels),
            "retrieval_only": evaluate_ranking(retrieved, qrels),
            "final_in_range": evaluate_ranking(final, adjusted_qrels),
            "retrieval_only_in_range": evaluate_ranking(retrieved, adjusted_qrels),
        },
        "scores": scores,
    }


def print_summary(results: dict):
    print(f"\n== Ranking: K={results['k']}, {results['criteria_model']}, {results['split']} "
          f"({results['out_of_range_pairs_removed']} out-of-range pairs removed for *_in_range) ==")
    eligible = results["eligible_share_of_top_k"]
    if eligible is not None:
        print(f"eligible share of top K: {eligible:.1%}")
    print(f"{'':<25}{'nDCG@10':>9}{'P@10':>8}{'MRR':>8}{'unjudged':>10}")
    for name, evaluation in results["evaluations"].items():
        s = evaluation["summary"]
        print(f"{name:<25}" + "".join(
            f"{s[key]:>{width}.3f}" if s[key] is not None else f"{'-':>{width}}"
            for key, width in [("ndcg@10", 9), ("p@10", 8), ("mrr", 8), ("unjudged_share@10", 10)]
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-end ranking eval on SIGIR (nDCG@10).")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--k", type=int, default=TOP_K, help="Trials per patient sent to criterion matching")
    parser.add_argument("--retrievers", default="bm25,medcpt", help="Comma-separated: bm25, medcpt")
    parser.add_argument("--n", type=int, default=RETRIEVE_N, help="Trials per ranked list")
    parser.add_argument("--c", type=int, default=RRF_C, help="RRF constant")
    parser.add_argument("--keyword-model", default=KEYWORD_MODEL)
    parser.add_argument("--criteria-model", default=CRITERIA_MODEL)
    parser.add_argument("--max-calls", type=int, default=MAX_CALLS,
                        help="Stop before starting if more uncached LLM calls could be made")
    parser.add_argument("--workers", type=int, default=10, help="Parallel LLM calls")
    args = parser.parse_args()

    names = [name.strip() for name in args.retrievers.split(",")]
    unknown = set(names) - {"bm25", "medcpt"}
    if unknown:
        parser.error(f"unknown retriever(s): {', '.join(sorted(unknown))}")

    setup_logging()
    results = run(args.split, args.k, names, args.n, args.c, args.keyword_model,
                  args.criteria_model, args.max_calls, args.workers)
    print_summary(results)
    save_results({**results, "llm": get_usage_tracker().summary()}, prefix="ranking")
