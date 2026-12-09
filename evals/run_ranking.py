"""End-to-end ranking eval (Track A, 3c): nDCG@10, P@10 and MRR on SIGIR patients.

evaluate_ranking() is the pure part: final rankings and qrels in, metrics out, no models.
The runner (keywords -> retrieval -> criterion matching on the top K -> rank_trials) comes next.
"""

from evals.metrics import (
    judged_only,
    mean_over_patients,
    ndcg_at_k,
    precision_at_k,
    reciprocal_rank,
)

METRIC_K = 10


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
