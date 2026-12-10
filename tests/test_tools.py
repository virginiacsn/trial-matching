"""Tests for the agent's tools. No LLM calls, network requests or model loading."""

import pytest
import requests

import tools
from data_loader import Trial, TrialDemographics
from eligibility import CriterionJudgment, TrialScore
from keywords import PatientKeywords
from tools import find_candidates, get_clinical_trial, render_trial, select_matches


def make_trial(trial_id: str, summary: str = "A summary.") -> Trial:
    return Trial(id=trial_id, title=f"Title {trial_id}", summary=summary, diseases=[], drugs=[],
                 phase=None, enrollment=None, inclusion="", exclusion="")


# --- find_candidates ---------------------------------------------------------

class FakeRetriever:
    """Returns every trial id in a fixed order, whatever the query."""

    def __init__(self, ids: list[str]):
        self.ids = ids

    def search(self, query: str, n: int) -> list[str]:
        return self.ids[:n]


TRIALS = {tid: make_trial(tid) for tid in "ABCD"}
RETRIEVERS = [FakeRetriever(list("ABCD"))]
DEMOGRAPHICS = {
    "A": TrialDemographics(min_age=18, max_age=999, sex="ALL"),  # adults only
    "C": TrialDemographics(min_age=0, max_age=999, sex="MALE"),
}                                                                # B and D: no data, always kept


def candidate_ids(k: int = 10, **patient) -> list[str]:
    patient = PatientKeywords(summary="", keywords=["x"], **patient)
    return [t.id for t in find_candidates(patient, TRIALS, RETRIEVERS, DEMOGRAPHICS, k)]


def test_find_candidates_keeps_retrieval_order():
    assert candidate_ids() == ["A", "B", "C", "D"]


def test_find_candidates_filters_before_cutting_to_k():
    # A and C are out of range: cutting to 2 first would leave only B
    assert candidate_ids(k=2, age=10, age_unit="years", sex="FEMALE") == ["B", "D"]


def test_find_candidates_converts_age_to_years():
    # 20 months is not 20 years, so the adults-only trial is dropped
    assert "A" not in candidate_ids(age=20, age_unit="months")


# --- select_matches ----------------------------------------------------------

@pytest.fixture
def fake_scores(monkeypatch):
    """Replace criterion matching with made-up scores: {trial id: score, or None if ineligible}."""
    def set_scores(scores: dict[str, float | None]) -> list[Trial]:
        # Patched in tools, where select_matches looks the name up: tools.py imported it from
        # eligibility, so changing eligibility.match_trials would have no effect.
        monkeypatch.setattr(tools, "match_trials", lambda note, trials, llm: [
            TrialScore(trial_id=t.id, decision="ineligible", score=0.0) if scores[t.id] is None
            else TrialScore(trial_id=t.id, decision="eligible", score=scores[t.id])
            for t in trials
        ])
        return [make_trial(tid) for tid in scores]
    return set_scores


def match_ids(candidates: list[Trial], n_results: int) -> list[str]:
    return [t.id for t, _ in select_matches("note", candidates, llm=None, n_results=n_results)]


# The ineligible trial comes first, so returning candidates unfiltered would fail the tests
MIXED = {"A": None, "B": 0.5, "C": 1.0}


def test_select_matches_never_returns_ineligible_trials(fake_scores):
    # Asks for more than are eligible: the list must be short, not padded with A
    assert match_ids(fake_scores(MIXED), n_results=3) == ["C", "B"]


def test_select_matches_returns_the_best_n(fake_scores):
    assert match_ids(fake_scores(MIXED), n_results=1) == ["C"]


def test_select_matches_pairs_each_trial_with_its_own_score(fake_scores):
    matches = select_matches("note", fake_scores(MIXED), llm=None, n_results=3)
    assert [(t.id, s.trial_id, s.score) for t, s in matches] == [("C", "C", 1.0), ("B", "B", 0.5)]


@pytest.mark.parametrize("scores", [{"A": None, "B": None}, {}])
def test_select_matches_empty_if_nothing_is_eligible(fake_scores, scores):
    assert match_ids(fake_scores(scores), n_results=3) == []


# --- render_trial ------------------------------------------------------------

def judgment(criterion: str, label: str) -> CriterionJudgment:
    return CriterionJudgment(criterion=criterion, label=label, reason="The reason.")


def render(inclusion=(), exclusion=(), summary="One. Two. Three.") -> str:
    score = TrialScore(trial_id="NCT1", decision="eligible", score=1.0,
                       inclusion=list(inclusion), exclusion=list(exclusion))
    return render_trial(make_trial("NCT1", summary), score)


def test_render_trial_full_format():
    text = render(
        inclusion=[judgment("Is an adult.", "true"), judgment("Has asthma", "unknown"),
                   judgment("If female, uses contraception", "not applicable")],
        exclusion=[judgment("Is pregnant", "false")],
    )
    assert text == """### Title NCT1 (NCT1)

**Description:** One. Two.

**Inclusion criteria:**

Met:
- Is an adult: The reason.

Needs more information:
- Has asthma

**Exclusion criteria:**

Ruled out:
- Is pregnant: The reason.

Needs more information:
- None

**Conclusion:** Potentially eligible"""


@pytest.mark.parametrize("inclusion, exclusion, conclusion", [
    ("true", "false", "Eligible"),
    ("unknown", "false", "Potentially eligible"),
    ("true", "unknown", "Potentially eligible"),
    ("true", "not applicable", "Eligible"),
])
def test_render_trial_conclusion(inclusion, exclusion, conclusion):
    text = render([judgment("a", inclusion)], [judgment("b", exclusion)])
    assert text.endswith(f"**Conclusion:** {conclusion}")


def test_render_trial_cleans_corpus_text():
    text = render([judgment("- Age\n  over 18", "true"), judgment("> 3 lesions", "unknown")],
                  summary="First line~continues here.")
    assert "- Age over 18: The reason." in text
    assert "- \\> 3 lesions" in text            # unescaped, ">" would show as a quote
    assert "**Description:** First line continues here." in text


def test_render_trial_without_summary():
    assert "**Description:** Not available." in render(summary="")


# --- get_clinical_trial ------------------------------------------------------

class FakeResponse:
    def __init__(self, studies: list[dict]):
        self.studies = studies

    def raise_for_status(self):
        pass

    def json(self) -> dict:
        return {"studies": self.studies}


@pytest.fixture
def fake_api(monkeypatch):
    """Replace ClinicalTrials.gov: answers with these studies (or raises) and records requested ids."""
    def set_response(studies=(), error: Exception | None = None) -> list[str]:
        requested = []

        def get(url, params, timeout):
            requested.append(params["filter.ids"])
            if error:
                raise error
            return FakeResponse(list(studies))

        monkeypatch.setattr(tools.requests, "get", get)
        return requested
    return set_response


def lookup(trial_id: str):
    return get_clinical_trial.invoke({"trial_id": trial_id})


STUDY = {"protocolSection": {"identificationModule": {"nctId": "NCT01470040", "briefTitle": "T"}}}


@pytest.mark.parametrize("bad_id", ["NCT123", "NCT123456789", "01470040", "hello", ""])
def test_get_clinical_trial_rejects_bad_ids_without_a_request(fake_api, bad_id):
    requested = fake_api([STUDY])
    assert "not a valid trial id" in lookup(bad_id)
    assert requested == []


@pytest.mark.parametrize("trial_id", ["NCT01470040", " nct01470040 "])
def test_get_clinical_trial_finds_trial(fake_api, trial_id):
    requested = fake_api([STUDY])
    assert lookup(trial_id).id == "NCT01470040"
    assert requested == ["NCT01470040"]           # spaces and case are cleaned up


def test_get_clinical_trial_none_if_not_found(fake_api):
    fake_api([])
    assert lookup("NCT99999999") is None


@pytest.mark.parametrize("error", [requests.Timeout(), requests.ConnectionError(),
                                   requests.HTTPError("500")])
def test_get_clinical_trial_returns_message_if_request_fails(fake_api, error):
    fake_api(error=error)
    assert "could not be reached" in lookup("NCT01470040")
