import pytest

from data_loader import Trial
from eligibility import (
    CriteriaResult,
    CriterionResult,
    match_trial,
    match_trials,
    score_trial,
    split_criteria,
    validate_results,
)


def result(
    criterion_id: int, label: str, evidence: list[int] | None = None
) -> CriterionResult:
    return CriterionResult(
        criterion_id=criterion_id, reason="r", evidence=evidence or [], label=label
    )


def results(*labels: str) -> list[CriterionResult]:
    return [result(i, label) for i, label in enumerate(labels)]


# --- split_criteria ---------------------------------------------------------


def test_split_on_blank_lines_and_strip():
    assert split_criteria("  Age > 18 \n\nType 2 diabetes\n") == [
        "Age > 18",
        "Type 2 diabetes",
    ]


def test_split_keeps_single_newlines_inside_a_criterion():
    assert split_criteria("Diabetes:\n- type 1\n- type 2\n\nAge > 18") == [
        "Diabetes:\n- type 1\n- type 2",
        "Age > 18",
    ]


def test_split_drops_empty_chunks():
    assert split_criteria("A\n\n\n\n  \n\nB") == ["A", "B"]


def test_split_empty_text():
    assert split_criteria("") == []


# --- score_trial ------------------------------------------------------------


def test_all_inclusion_met_no_exclusion_text():
    assert score_trial(results("true", "true"), []) == ("eligible", 1.0)


def test_inclusion_false_is_ineligible():
    assert score_trial(results("true", "false"), []) == ("ineligible", 0)


def test_exclusion_true_is_ineligible():
    assert score_trial(results("true"), results("false", "true")) == ("ineligible", 0)


def test_exclusion_false_stays_eligible():
    assert score_trial(results("true"), results("false", "false")) == ("eligible", 1.0)


def test_not_applicable_is_ignored_in_share():
    assert score_trial(results("true", "not applicable"), []) == ("eligible", 1.0)


def test_unknown_lowers_share_and_adds_penalty():
    decision, score = score_trial(results("true", "unknown"), [])
    assert decision == "eligible"
    assert score == 0.5 - 0.05


def test_all_not_applicable_does_not_divide_by_zero():
    assert score_trial(results("not applicable"), []) == ("eligible", 0.0)


def test_unknown_exclusion_does_not_exclude():
    assert score_trial(results("true"), results("unknown"))[0] == "eligible"


# --- validate_results -------------------------------------------------------


def test_valid_results_have_no_errors():
    assert validate_results([result(0, "true", [0, 1]), result(1, "false")], 2, 2) == []


def test_missing_criterion():
    errors = validate_results([result(0, "true")], 2, 1)
    assert len(errors) == 1 and "not evaluated" in errors[0]


def test_extra_criterion():
    errors = validate_results([result(0, "true"), result(5, "true")], 1, 1)
    assert len(errors) == 1 and "not criterion ids" in errors[0]


def test_duplicate_criterion():
    errors = validate_results([result(0, "true"), result(0, "false")], 1, 1)
    assert len(errors) == 1 and "duplicated" in errors[0]


def test_evidence_out_of_range():
    errors = validate_results(
        [result(0, "true", [0, 3]), result(1, "true", [-1])], 2, 2
    )
    assert len(errors) == 1 and "out of range" in errors[0]


# --- match_trial (with a fake LLM, no API calls) -----------------------------


class FakeLLM:
    """Stands in for a chat model: records each prompt and returns fixed labels per kind."""

    def __init__(self, inclusion: list[str], exclusion: list[str]):
        self.labels = {"inclusion": inclusion, "exclusion": exclusion}
        self.prompts: list[str] = []

    def with_structured_output(self, schema):
        return self

    def invoke(self, prompt: str) -> CriteriaResult:
        self.prompts.append(prompt)
        kind = "exclusion" if "Trial exclusion criteria:" in prompt else "inclusion"
        return CriteriaResult(results=results(*self.labels[kind]))


def make_trial(inclusion: str, exclusion: str) -> Trial:
    return Trial(
        id="NCT0",
        title="t",
        summary="s",
        diseases=[],
        drugs=[],
        phase=None,
        enrollment=None,
        inclusion=inclusion,
        exclusion=exclusion,
    )


NOTE = "A 60-year-old man with diabetes. He smokes."


def test_match_trial_sends_exclusion_criteria_in_exclusion_call():
    llm = FakeLLM(inclusion=["true"], exclusion=["false"])
    match_trial(NOTE, make_trial("Has diabetes", "Is pregnant"), llm)

    assert len(llm.prompts) == 2
    exclusion_prompt = llm.prompts[1]
    assert "Is pregnant" in exclusion_prompt
    assert "Has diabetes" not in exclusion_prompt


def test_match_trial_skips_exclusion_call_when_inclusion_fails():
    llm = FakeLLM(inclusion=["false"], exclusion=["false"])
    score = match_trial(NOTE, make_trial("Has asthma", "Is pregnant"), llm)

    assert len(llm.prompts) == 1
    assert score.decision == "ineligible"


def test_match_trial_without_exclusion_text():
    llm = FakeLLM(inclusion=["true"], exclusion=[])
    score = match_trial(NOTE, make_trial("Has diabetes", ""), llm)

    assert len(llm.prompts) == 1
    assert (score.trial_id, score.decision, score.score) == ("NCT0", "eligible", 1.0)


# --- match_trials (parallel) -------------------------------------------------

def test_match_trials_same_results_and_order_as_a_loop():
    trials = [
        make_trial("Has diabetes", "Is pregnant").model_copy(update={"id": f"NCT{i}"})
        for i in range(5)
    ]
    expected = [match_trial(NOTE, t, FakeLLM(["true"], ["false"])) for t in trials]

    llm = FakeLLM(inclusion=["true"], exclusion=["false"])
    got = match_trials(NOTE, trials, llm, max_workers=3)

    assert got == expected                                  # same scores, input order kept
    assert [s.trial_id for s in got] == [f"NCT{i}" for i in range(5)]
    assert len(llm.prompts) == 10                           # 2 calls per trial, none lost


def test_match_trials_raises_if_a_trial_fails():
    class FailingLLM(FakeLLM):
        def invoke(self, prompt):
            raise RuntimeError("API down")

    with pytest.raises(RuntimeError, match="API down"):
        match_trials(NOTE, [make_trial("Has diabetes", "")], FailingLLM([], []))
