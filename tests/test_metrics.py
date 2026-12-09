import math

import pytest

from evals.metrics import (
    get_dcg,
    judged_only,
    k_for_recall,
    mean_over_patients,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    relevant_set,
)

# Shared example patients
THREE_RELEVANT = {"A": 1, "B": 1, "C": 1, "D": 0}  # relevant: A, B, C
GRADED = {"A": 0, "B": 2, "C": 1, "D": 1}  # relevant: B, C, D; strict (label 2): B
NOTHING_RELEVANT = {"A": 0}


# --- relevant_set ------------------------------------------------------------


def test_relevant_set_default_and_strict():
    assert relevant_set(GRADED) == {"B", "C", "D"}
    assert relevant_set(GRADED, min_label=2) == {"B"}


# --- recall_at_k -------------------------------------------------------------


def test_recall_only_counts_top_k():
    assert recall_at_k(["A", "D", "X"], THREE_RELEVANT, k=1) == pytest.approx(1 / 3)


def test_recall_zero_when_relevant_exist_but_none_found():
    assert recall_at_k(["D", "X"], THREE_RELEVANT, k=2) == 0.0


def test_recall_none_when_nothing_relevant():
    assert recall_at_k(["A"], NOTHING_RELEVANT, k=1) is None


def test_recall_strict_variant():
    assert recall_at_k(["A", "B"], {"A": 2, "B": 1}, k=1, min_label=2) == 1.0


def test_recall_counts_duplicate_ids_once():
    assert recall_at_k(["A", "A", "B"], THREE_RELEVANT, k=3) == pytest.approx(2 / 3)


# --- k_for_recall ------------------------------------------------------------


@pytest.mark.parametrize(
    "ranking, target, expected",
    [
        (["A", "D", "B"], 0.3, 1),
        (["A", "D", "B"], 0.6, 3),
        (
            ["D", "A", "B"],
            0.6,
            3,
        ),  # first trial not relevant: recall 0.0 must not stop it
        (["A", "B", "C"], 0.9, 3),  # default target reached at the last trial
    ],
)
def test_k_for_recall_reaches_target(ranking, target, expected):
    assert k_for_recall(ranking, THREE_RELEVANT, target) == expected


def test_k_for_recall_default_target_is_0_9():
    assert k_for_recall(["A", "B", "C"], THREE_RELEVANT) == 3


def test_k_for_recall_none_when_ranking_ends_first():
    assert (
        k_for_recall(["A", "D", "B"], THREE_RELEVANT, 0.9) is None
    )  # C never retrieved


def test_k_for_recall_none_for_empty_ranking():
    assert k_for_recall([], THREE_RELEVANT, 0.5) is None


def test_k_for_recall_none_when_nothing_relevant():
    assert k_for_recall(["A"], NOTHING_RELEVANT, 0.9) is None


def test_k_for_recall_strict_variant():
    assert (
        k_for_recall(["A"], {"A": 1}, 0.5, min_label=2) is None
    )  # no label 2: no crash
    assert k_for_recall(["B", "A"], {"A": 2, "B": 1}, 0.5, min_label=2) == 2


# --- precision_at_k ----------------------------------------------------------


def test_precision_hand_computed():
    assert precision_at_k(["B", "A", "C"], GRADED, k=2) == 0.5


def test_precision_divides_by_k_when_ranking_is_shorter():
    assert precision_at_k(["B", "C"], GRADED, k=10) == 0.2


def test_precision_counts_unjudged_as_not_relevant():
    assert precision_at_k(["B", "X", "C"], GRADED, k=2) == 0.5


def test_precision_strict_variant():
    assert precision_at_k(["C", "B"], GRADED, k=2, min_label=2) == 0.5


def test_precision_none_when_nothing_relevant():
    assert precision_at_k(["A"], NOTHING_RELEVANT, k=10) is None


# --- reciprocal_rank ---------------------------------------------------------


def test_reciprocal_rank_first_relevant_at_rank_2():
    assert reciprocal_rank(["A", "B", "C"], GRADED) == 0.5


def test_reciprocal_rank_zero_when_none_retrieved():
    assert reciprocal_rank(["A", "X"], GRADED) == 0.0


def test_reciprocal_rank_strict_variant():
    assert reciprocal_rank(["C", "B"], GRADED, min_label=2) == 0.5


def test_reciprocal_rank_none_when_nothing_relevant():
    assert reciprocal_rank(["A"], NOTHING_RELEVANT) is None


# --- judged_only -------------------------------------------------------------


def test_judged_only_drops_unjudged_keeps_label_0_and_order():
    assert judged_only(["X", "A", "Y", "C", "B"], GRADED) == ["A", "C", "B"]


def test_condensed_list_changes_precision():
    # X takes a top-2 slot in the full ranking; dropping it moves C up
    ranking = ["B", "X", "C"]
    assert precision_at_k(ranking, GRADED, k=2) == 0.5
    assert precision_at_k(judged_only(ranking, GRADED), GRADED, k=2) == 1.0


# --- get_dcg and ndcg_at_k ---------------------------------------------------


def test_dcg_discounts_by_log2_of_rank_plus_one():
    assert get_dcg([2, 1]) == pytest.approx(2 / 1 + 1 / math.log2(3))
    assert get_dcg([]) == 0


def test_ndcg_hand_computed():
    dcg = 0 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4)
    idcg = (
        2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    )  # ideal labels [2, 1, 1, 0]
    assert ndcg_at_k(["A", "B", "C"], GRADED, k=10) == pytest.approx(
        dcg / idcg
    )  # ≈ 0.563


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["B", "C", "D", "A"], GRADED, k=10) == pytest.approx(1.0)


def test_ndcg_ideal_uses_all_labels_not_just_retrieved():
    # Missing the label-2 trial B must cost score
    assert ndcg_at_k(["C"], GRADED, k=10) < 1
    assert ndcg_at_k(["C", "B"], GRADED, k=1) == pytest.approx(
        0.5
    )  # ideal top-1 is label 2


def test_ndcg_unjudged_keeps_its_position():
    assert ndcg_at_k(["X", "A"], {"A": 1}, k=10) == pytest.approx(1 / math.log2(3))


def test_ndcg_empty_ranking_is_zero():
    assert ndcg_at_k([], GRADED, k=10) == 0.0


def test_ndcg_none_when_nothing_relevant():
    assert ndcg_at_k(["A"], NOTHING_RELEVANT, k=10) is None


# --- mean_over_patients ------------------------------------------------------


def test_mean_counts_zero_and_skips_none():
    # 0.0 is a real result (nothing found); only None (nothing to find) is skipped
    mean, skipped = mean_over_patients({"p1": 1.0, "p2": 0.0, "p3": None})
    assert mean == 0.5
    assert skipped == ["p3"]


def test_mean_none_when_every_patient_skipped():
    assert mean_over_patients({"p1": None, "p2": None}) == (None, ["p1", "p2"])


def test_mean_of_empty_dict():
    assert mean_over_patients({}) == (None, [])
