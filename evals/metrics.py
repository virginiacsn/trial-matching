import math


def relevant_set(qrels: dict[str, int], min_label: int = 1) -> set[str]:
    """Trial ids labelled at least min_label."""
    return {tid for tid, label in qrels.items() if label >= min_label}


def recall_at_k(
    ranking: list[str], qrels: dict[str, int], k: int, min_label: int = 1
) -> float | None:
    """Share of the relevant trials in the top k. None if the patient has no relevant trials."""
    relevant = relevant_set(qrels, min_label)
    if not relevant:
        return None
    return len(set(ranking[:k]) & relevant) / len(relevant)


def k_for_recall(
    ranking: list[str], qrels: dict[str, int], target: float = 0.9, min_label: int = 1
) -> int | None:
    """Smallest k with recall >= target.

    None if the patient has no relevant trials, or if the ranking ends first.
    """
    relevant = relevant_set(qrels, min_label)
    if not relevant:
        return None
    found = set()
    for k, tid in enumerate(ranking, start=1):
        if tid in relevant:
            found.add(tid)
            if len(found) / len(relevant) >= target:
                return k
    return None


def precision_at_k(
    ranking: list[str], qrels: dict[str, int], k: int, min_label: int = 1
) -> float | None:
    """Share of the top k that are relevant, divided by k even if the ranking is shorter (as trec_eval).

    None if the patient has no relevant trials.
    """
    relevant = relevant_set(qrels, min_label)
    if not relevant:
        return None
    return len(set(ranking[:k]) & relevant) / k


def reciprocal_rank(
    ranking: list[str], qrels: dict[str, int], min_label: int = 1
) -> float | None:
    """1 / rank of the first relevant trial (ranks start at 1); its mean over patients is MRR.

    0.0 if no relevant trial is in the ranking; None if the patient has no relevant trials.
    """
    relevant = relevant_set(qrels, min_label)
    if not relevant:
        return None
    for k, tid in enumerate(ranking, start=1):
        if tid in relevant:
            return 1 / k
    return 0.0


def get_dcg(labels: list[int]) -> float:
    """Discounted cumulative gain of labels given in rank order (rank 1 first): sum of label / log2(rank + 1)."""
    return sum(label / math.log2(i + 1) for i, label in enumerate(labels, start=1))


def ndcg_at_k(ranking: list[str], qrels: dict[str, int], k: int) -> float | None:
    """Graded nDCG@k: DCG of the top k over the DCG of the ideal ranking.

    Gain is the label itself (0/1/2), as in trec_eval; unjudged trials have gain 0 and
    keep their position. The ideal ranking uses all of the patient's labels, not just
    the retrieved ones, so missing a relevant trial lowers the score.
    None if the patient has no relevant trials.
    """
    relevant = relevant_set(qrels, 1)
    if not relevant:
        return None

    scores = [qrels.get(tid, 0) for tid in ranking[:k]]
    perfect_scores = sorted(qrels.values(), reverse=True)[:k]

    dcg = get_dcg(scores)
    idcg = get_dcg(perfect_scores)

    return dcg / idcg


def judged_only(ranking: list[str], qrels: dict[str, int]) -> list[str]:
    """The ranking without unjudged trials (not in qrels), order kept; label-0 trials stay.

    TrialGPT computes P@10 and nDCG@10 on this condensed list. Apply it before those
    metrics, not before recall: there, unjudged trials count as not relevant.
    """
    return [tid for tid in ranking if tid in qrels]


def mean_over_patients(
    values: dict[str, float | None],
) -> tuple[float | None, list[str]]:
    """Mean of a metric over patients, skipping None (patients with no relevant trials).

    Returns (mean, skipped patient ids). The mean is None if every patient was skipped.
    A value of 0.0 is a real result and is averaged, not skipped.
    """
    valid = [v for v in values.values() if v is not None]
    skipped = [pid for pid, v in values.items() if v is None]
    mean = sum(valid) / len(valid) if valid else None
    return mean, skipped
