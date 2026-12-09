import math

import pytest

from evals.run_ranking import evaluate_ranking

# p1: judged list is b(0), a(2), c(1); u1 and u2 are unjudged
QRELS = {"p1": {"a": 2, "b": 0, "c": 1}, "p2": {"x": 0}}
RANKINGS = {"p1": ["u1", "b", "a", "u2", "c"], "p2": ["x", "y"]}


def test_hand_computed_example():
    result = evaluate_ranking(RANKINGS, QRELS, k=3)
    m = result["per_patient"]["p1"]

    dcg = 2 / math.log2(3) + 1 / 2            # labels 0, 2, 1 at ranks 1-3
    idcg = 2 + 1 / math.log2(3)               # ideal: 2, 1, 0
    assert m["ndcg@3"] == pytest.approx(dcg / idcg)
    assert m["p@3"] == pytest.approx(2 / 3)
    assert m["rr"] == 0.5                     # first relevant (a) is 2nd once u1 is dropped
    assert m["unjudged_share@3"] == pytest.approx(1 / 3)  # u1 in the original top 3


def test_patient_with_no_relevant_trials_is_skipped():
    result = evaluate_ranking(RANKINGS, QRELS, k=3)
    assert result["skipped"] == ["p2"]
    assert result["n_patients"] == 1
    assert result["per_patient"]["p2"]["ndcg@3"] is None


def test_summary_averages_evaluable_patients_only():
    result = evaluate_ranking(RANKINGS, QRELS, k=3)
    summary, p1 = result["summary"], result["per_patient"]["p1"]
    assert summary["ndcg@3"] == pytest.approx(p1["ndcg@3"])
    assert summary["mrr"] == pytest.approx(p1["rr"])
    # p2's unjudged share (0.5) is left out with its metrics
    assert summary["unjudged_share@3"] == pytest.approx(1 / 3)


def test_all_unjudged_top_k_is_condensed_away():
    ranking = [f"u{i}" for i in range(10)] + ["a"]
    result = evaluate_ranking({"p": ranking}, {"p": {"a": 2}}, k=10)
    m = result["per_patient"]["p"]
    assert m["unjudged_share@10"] == 1.0
    assert m["rr"] == 1.0                     # a is first among judged trials
    assert m["ndcg@10"] == 1.0
    assert m["p@10"] == pytest.approx(1 / 10)  # divided by k, not by list length


def test_perfect_ranking():
    qrels = {"p": {"a": 2, "b": 1, "c": 0}}
    m = evaluate_ranking({"p": ["a", "b", "c"]}, qrels, k=10)["per_patient"]["p"]
    assert m["ndcg@10"] == pytest.approx(1.0)
    assert m["rr"] == 1.0
    assert m["unjudged_share@10"] == 0.0


def test_no_relevant_trial_retrieved_scores_zero_not_none():
    m = evaluate_ranking({"p": ["b"]}, {"p": {"a": 2, "b": 0}}, k=10)["per_patient"]["p"]
    assert m["ndcg@10"] == 0.0
    assert m["p@10"] == 0.0
    assert m["rr"] == 0.0


def test_empty_ranking():
    result = evaluate_ranking({"p": []}, {"p": {"a": 1}}, k=10)
    m = result["per_patient"]["p"]
    assert m["unjudged_share@10"] == 0.0
    assert m["rr"] == 0.0
    assert result["n_patients"] == 1


def test_default_k_is_10():
    result = evaluate_ranking(RANKINGS, QRELS)
    assert set(result["summary"]) == {"ndcg@10", "p@10", "mrr", "unjudged_share@10"}
