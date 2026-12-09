import pytest
from pydantic import ValidationError

from data_loader import Trial
from eligibility import (
    CriteriaResult,
    CriterionResult,
    TrialScore,
    evaluate_criteria,
    match_trial,
    match_trials,
    rank_trials,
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


def test_split_puts_header_in_front_of_each_criterion_under_it():
    text = "DISEASE CHARACTERISTICS:\n\nAsthma\n\nFEV1 < 80%\n\nAllowed:\n\nInhaled steroids"
    assert split_criteria(text) == [
        "DISEASE CHARACTERISTICS: Asthma",
        "DISEASE CHARACTERISTICS: FEV1 < 80%",
        "Allowed: Inhaled steroids",
    ]


def test_split_joins_consecutive_headers():
    text = "PATIENT CHARACTERISTICS:\n\nRenal:\n\nCreatinine < 2\n\nHepatic:\n\nBilirubin normal"
    assert split_criteria(text) == [
        "PATIENT CHARACTERISTICS: Renal: Creatinine < 2",
        "Hepatic: Bilirubin normal",
    ]


def test_split_drops_placeholders_and_trailing_header():
    text = "Not specified\n\nNone.\n\nAge > 18\n\n-\n\nPRIOR CONCURRENT THERAPY:"
    assert split_criteria(text) == ["Age > 18"]


def test_split_long_line_ending_with_colon_is_a_criterion():
    long = "Patients must have received at least two prior lines of chemotherapy, including:"
    assert split_criteria(long + "\n\nAge > 18") == [long, "Age > 18"]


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


def test_no_inclusion_criteria_is_eligible_with_score_0():
    assert score_trial([], []) == ("eligible", 0.0)
    assert score_trial([], results("false")) == ("eligible", 0.0)


def test_no_inclusion_criteria_still_excluded_by_exclusion():
    assert score_trial([], results("true")) == ("ineligible", 0.0)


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


# --- evaluate_criteria: unparseable output ------------------------------------

def parse_error():
    """The error the structured-output parser raises for a result without a label."""
    try:
        CriterionResult(criterion_id=0, reason="r", evidence=[])
    except ValidationError as e:
        return e


class UnparseableLLM(FakeLLM):
    """Fails to parse the first `failures` calls, then answers like FakeLLM."""

    def __init__(self, failures: int, labels: list[str]):
        super().__init__(inclusion=labels, exclusion=labels)
        self.failures = failures

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if len(self.prompts) <= self.failures:
            raise parse_error()
        kind = "exclusion" if "Trial exclusion criteria:" in prompt else "inclusion"
        return CriteriaResult(results=results(*self.labels[kind]))


def test_missing_criterion_ids_are_filled_from_position():
    from eligibility import fill_missing_ids

    got = fill_missing_ids([
        CriterionResult(criterion_id=0, reason="r", evidence=[], label="true"),
        CriterionResult(reason="r", evidence=[], label="false"),
        CriterionResult(reason="r", evidence=[], label="unknown"),
    ])
    assert [r.criterion_id for r in got] == [0, 1, 2]
    assert [r.label for r in got] == ["true", "false", "unknown"]


def test_given_wrong_ids_are_kept_so_validation_still_catches_them():
    from eligibility import fill_missing_ids

    got = fill_missing_ids([
        CriterionResult(criterion_id=5, reason="r", evidence=[], label="true"),
        CriterionResult(reason="r", evidence=[], label="true"),
    ])
    assert [r.criterion_id for r in got] == [5, 1]
    assert validate_results(got, n_criteria=2, n_sentences=1)  # 0 missing, 5 not an id


def test_unparseable_output_is_retried():
    llm = UnparseableLLM(failures=1, labels=["true", "false"])
    got = evaluate_criteria(["s0"], ["c0", "c1"], "inclusion", llm)
    assert [r.label for r in got] == ["true", "false"]
    assert len(llm.prompts) == 2
    assert "did not match the required format" in llm.prompts[1]


def test_unparseable_twice_falls_back_to_unknown_and_is_not_cached(tmp_path, monkeypatch):
    import eligibility

    monkeypatch.setattr(eligibility, "CRITERIA_CACHE_DIR", tmp_path)
    llm = UnparseableLLM(failures=2, labels=["true", "true"])
    got = evaluate_criteria(["s0"], ["c0", "c1"], "inclusion", llm, cache_model="m")
    assert [(r.criterion_id, r.label) for r in got] == [(0, "unknown"), (1, "unknown")]
    assert not list(tmp_path.rglob("*.json"))  # nothing cached, so the next run retries


def test_match_trial_survives_unparseable_output():
    llm = UnparseableLLM(failures=2, labels=["true"])
    score = match_trial(NOTE, make_trial("Has diabetes", ""), llm)
    assert score.decision == "eligible"           # unknown inclusion: eligible, penalized
    assert score.score == pytest.approx(-0.05)


# --- rank_trials -------------------------------------------------------------

def eligible(trial_id: str, score: float) -> TrialScore:
    return TrialScore(trial_id=trial_id, decision="eligible", score=score)


def ineligible(trial_id: str) -> TrialScore:
    return TrialScore(trial_id=trial_id, decision="ineligible", score=0.0)


def test_rank_higher_score_moves_ahead_of_retrieval_order():
    got = rank_trials(["a", "b", "c"], [eligible("a", 0.2), eligible("b", 0.5), eligible("c", 0.9)])
    assert got == ["c", "b", "a"]


def test_rank_equal_scores_keep_retrieval_order():
    got = rank_trials(["a", "b", "c"], [eligible("c", 0.5), eligible("a", 0.5), eligible("b", 0.5)])
    assert got == ["a", "b", "c"]


def test_rank_unscored_trials_follow_eligible_in_retrieval_order():
    got = rank_trials(["a", "b", "c", "d"], [eligible("b", 0.5)])
    assert got == ["b", "a", "c", "d"]


def test_rank_ineligible_go_last_behind_unscored():
    got = rank_trials(["a", "b", "c", "d"], [ineligible("a"), eligible("b", 0.1)])
    assert got == ["b", "c", "d", "a"]


def test_rank_ineligible_keep_retrieval_order():
    got = rank_trials(["a", "b", "c"], [ineligible("c"), ineligible("a"), eligible("b", 0.0)])
    assert got == ["b", "a", "c"]


def test_rank_eligible_with_zero_score_still_ahead_of_unscored():
    # An eligible trial with only "not applicable" criteria scores 0.0 but was checked.
    got = rank_trials(["a", "b"], [eligible("b", 0.0)])
    assert got == ["b", "a"]


def test_rank_negative_score_still_eligible_group():
    # Many unknowns can push the score below 0 (0.05 penalty each).
    got = rank_trials(["a", "b", "c"], [eligible("b", -0.1), eligible("c", 0.3)])
    assert got == ["c", "b", "a"]


def test_rank_keeps_every_retrieved_trial_once():
    ids = [f"NCT{i}" for i in range(20)]
    scores = [eligible(ids[i], i / 10) for i in range(0, 10, 2)] + [ineligible(ids[i]) for i in range(1, 10, 2)]
    got = rank_trials(ids, scores)
    assert sorted(got) == sorted(ids)


def test_rank_no_scores_is_retrieval_order():
    assert rank_trials(["a", "b", "c"], []) == ["a", "b", "c"]
