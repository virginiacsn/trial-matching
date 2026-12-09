import pytest

import keywords
from evals.run_retrieval import build_queries, evaluate_retrieval
from keywords import PatientKeywords

QRELS = {
    "p1": {"A": 1, "B": 1, "C": 0},        # relevant: A, B
    "p2": {"D": 2},                        # relevant: D
    "p3": {"E": 0},                        # nothing relevant: skipped
}


def test_summary_is_mean_over_evaluable_patients():
    rankings = {"p1": ["A", "X", "B"], "p2": ["Y", "D"], "p3": ["E"]}
    result = evaluate_retrieval(rankings, QRELS, ks=[1, 3])

    assert result["n_patients"] == 2
    assert result["skipped"] == ["p3"]
    assert result["summary"]["recall@1"] == pytest.approx((1 / 2 + 0) / 2)
    assert result["summary"]["recall@3"] == pytest.approx((1 + 1) / 2)


def test_per_patient_values_are_kept():
    result = evaluate_retrieval({"p1": ["A", "X", "B"]}, QRELS, ks=[1])
    assert result["per_patient"]["p1"] == {"recall@1": 0.5, "k_for_recall": 3}


def test_k_for_recall_median_counts_not_reached_as_infinite():
    qrels = {**QRELS, "p4": {"F": 1}}
    rankings = {
        "p1": ["A", "B"],      # 90% reached at k=2
        "p2": ["Y", "Z"],      # D never retrieved: not reached (counts as infinity)
        "p4": ["F"],           # reached at k=1
    }
    summary = evaluate_retrieval(rankings, qrels, ks=[1])["summary"]["k_for_recall"]

    assert summary["not_reached"] == ["p2"]
    assert summary["median"] == 2      # median of [2, inf, 1], not of [2, 1] (which would be 1.5)


def test_median_is_none_when_most_patients_never_reach_target():
    rankings = {"p1": ["X"], "p2": ["Y"]}
    summary = evaluate_retrieval(rankings, QRELS, ks=[1])["summary"]["k_for_recall"]
    assert summary["median"] is None
    assert summary["not_reached"] == ["p1", "p2"]


def test_strict_variant_uses_only_label_2():
    rankings = {"p1": ["A", "B"], "p2": ["D"]}
    result = evaluate_retrieval(rankings, QRELS, ks=[1], min_label=2)
    assert result["skipped"] == ["p1"]                # p1 has no label-2 trials
    assert result["summary"]["recall@1"] == 1.0       # p2 finds D at rank 1


# --- build_queries (keyword extraction faked: no API calls) ------------------

NOTES = {"p1": "A 60-year-old man with chest pain."}


@pytest.fixture
def fake_keywords(monkeypatch):
    calls = []

    def fake_get_cached_keywords(notes, model):
        calls.append((sorted(notes), model))
        return {pid: PatientKeywords(summary="Likely angina.", keywords=["Angina", "chest pain"])
                for pid in notes}

    monkeypatch.setattr(keywords, "get_cached_keywords", fake_get_cached_keywords)
    return calls


def test_raw_note_query_never_calls_the_llm(fake_keywords):
    assert build_queries("raw_note", NOTES, "m") == {"p1": [NOTES["p1"]]}
    assert fake_keywords == []


def test_keywords_query_uses_the_ranked_keywords(fake_keywords):
    assert build_queries("keywords", NOTES, "m") == {"p1": ["angina", "chest pain"]}
    assert fake_keywords == [(["p1"], "m")]       # only the given patients, with the given model


def test_summary_query_is_one_query(fake_keywords):
    assert build_queries("summary", NOTES, "m") == {"p1": ["Likely angina."]}
