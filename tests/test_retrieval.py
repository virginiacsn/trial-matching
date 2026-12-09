import numpy as np
import pytest

import retrieval
from data_loader import Trial
from retrieval import (
    BM25Retriever,
    fuse,
    get_medcpt_input,
    load_or_encode_trials,
    retrieve,
)


def make_trial(
    tid: str, title: str = "", diseases=(), inclusion: str = "", summary: str = ""
) -> Trial:
    return Trial(
        id=tid,
        title=title,
        summary=summary,
        diseases=list(diseases),
        drugs=[],
        phase=None,
        enrollment=None,
        inclusion=inclusion,
        exclusion="",
    )


class FakeRetriever:
    """Returns fixed rankings per query, so retrieve() can be tested without models."""

    def __init__(self, results: dict[str, list[str]]):
        self.results = results
        self.calls = []

    def search(self, query: str, n: int) -> list[str]:
        self.calls.append((query, n))
        return self.results[query][:n]


class OtherFakeRetriever(FakeRetriever):
    """Same behaviour, different class name, so retrieve() keeps both lists."""


# fuse


def test_fuse_score_matches_hand_calculation():
    ranked = {"a": [["T1"], ["T2", "T1"]]}
    scores = dict(fuse(ranked, c=20))
    # T1: rank 0 for keyword 0 (weight 1) + rank 1 for keyword 1 (weight 1/2)
    assert scores["T1"] == pytest.approx(1 / 20 + 0.5 / 21)
    assert scores["T2"] == pytest.approx(0.5 / 20)


def test_fuse_sorts_best_first():
    ranked = {"a": [["T3", "T2", "T1"]]}
    assert [tid for tid, _ in fuse(ranked)] == ["T3", "T2", "T1"]


def test_fuse_sums_across_retrievers():
    one = dict(fuse({"a": [["T1"]]}))
    two = dict(fuse({"a": [["T1"]], "b": [["T1"]]}))
    assert two["T1"] == pytest.approx(2 * one["T1"])


def test_fuse_custom_keyword_weight():
    ranked = {"a": [["T1"], ["T2"]]}
    scores = dict(fuse(ranked, keyword_weight=lambda i: 1.0))
    assert scores["T1"] == pytest.approx(scores["T2"])


def test_fuse_empty_input():
    assert fuse({}) == []


# retrieve


def test_retrieve_fuses_and_keeps_top_k():
    a = FakeRetriever({"x": ["T1", "T2", "T3"], "y": ["T2", "T4"]})
    b = OtherFakeRetriever({"x": ["T2", "T1"], "y": ["T4", "T5"]})
    result = retrieve(["x", "y"], [a, b], k=2)
    assert [tid for tid, _ in result] == ["T2", "T1"]


def test_retrieve_calls_every_keyword_with_n():
    a = FakeRetriever({"x": ["T1"], "y": ["T2"]})
    retrieve(["x", "y"], [a], n=7)
    assert a.calls == [("x", 7), ("y", 7)]


# BM25Retriever


def test_bm25_ranks_matching_trial_first():
    trials = {
        "A": make_trial("A", title="diabetes insulin study"),
        "B": make_trial("B", title="breast cancer trial"),
        "C": make_trial("C", title="lung cancer trial"),
    }
    r = BM25Retriever(trials)
    assert r.search("breast cancer", 1) == ["B"]


def test_bm25_is_case_insensitive():
    trials = {
        "A": make_trial("A", title="Asthma in Children"),
        "B": make_trial("B", title="heart failure"),
        "C": make_trial("C", title="kidney disease"),
    }
    assert BM25Retriever(trials).search("ASTHMA", 1) == ["A"]


def test_bm25_returns_n_ids():
    trials = {t: make_trial(t, title=f"trial {t}") for t in ["A", "B", "C", "D"]}
    assert len(BM25Retriever(trials).search("trial", 2)) == 2


# MedCPT helpers (no model is loaded)


def test_get_medcpt_input_is_title_body_pair():
    tr = make_trial("A", title="T", summary="S", inclusion="I")
    assert get_medcpt_input(tr) == ["T", "S I"]


def test_load_or_encode_trials_uses_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "EMBEDDING_CACHE_DIR", tmp_path)
    calls = []

    def fake_encode(trials):
        calls.append(1)
        return np.ones((len(trials), 768), dtype=np.float32)

    monkeypatch.setattr(retrieval, "encode_trials", fake_encode)
    trials = {"A": make_trial("A", title="x"), "B": make_trial("B", title="y")}

    first = load_or_encode_trials(trials)
    second = load_or_encode_trials(trials)

    assert first.shape == (2, 768)
    assert np.array_equal(first, second)
    assert len(calls) == 1  # second call loaded from disk


def test_load_or_encode_trials_new_cache_when_text_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "EMBEDDING_CACHE_DIR", tmp_path)
    monkeypatch.setattr(retrieval, "encode_trials", lambda t: np.zeros((len(t), 768)))

    load_or_encode_trials({"A": make_trial("A", title="old title")})
    load_or_encode_trials({"A": make_trial("A", title="new title")})

    assert len(list(tmp_path.glob("medcpt_*.npz"))) == 2
