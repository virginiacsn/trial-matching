"""Criterion-level eligibility (Track A, step 3): label each criterion with an LLM, then score the trial."""

import collections
import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from langchain_core.exceptions import OutputParserException
from nltk import sent_tokenize
from pydantic import BaseModel, Field, ValidationError

from config import CRITERIA_CACHE_DIR
from data_loader import Trial
from prompts import get_criteria_prompt

logger = logging.getLogger(__name__)


# --- Data models -------------------------------------------------------------

CriterionLabel = Literal["true", "false", "unknown", "not applicable"]


# The class docstrings and field descriptions are sent to the model as the tool schema.
# Field order matters: the model writes the reason before the label.
class CriterionResult(BaseModel):
    """The evaluation of one criterion."""
    # Optional because the model sometimes leaves it out after the first result; a missing
    # id is filled in from the result's position (fill_missing_ids).
    criterion_id: int | None = Field(
        None, description="ID of the criterion, from the numbered criteria list."
    )
    reason: str = Field(description="Reasoning about this criterion, in 1-2 sentences.")
    evidence: list[int] = Field(
        description="IDs of the patient note sentences used as evidence; empty if none."
    )
    label: CriterionLabel


class CriteriaResult(BaseModel):
    """One evaluation for every criterion in the list, in order, each with its criterion_id."""
    results: list[CriterionResult]


def fill_missing_ids(results: list[CriterionResult]) -> list[CriterionResult]:
    """Give a result with no criterion_id the id of its position in the list.

    Results that have an id keep it, so wrong or duplicate ids are still caught by
    validate_results.
    """
    return [r if r.criterion_id is not None else r.model_copy(update={"criterion_id": i})
            for i, r in enumerate(results)]


class CriterionJudgment(BaseModel):
    """One criterion's text with the model's label and reason, for showing to the user."""
    criterion: str
    label: CriterionLabel
    reason: str


class TrialScore(BaseModel):
    """Final verdict for one trial: eligible trials are ranked by score, ineligible ones after them.

    exclusion is empty if an inclusion criterion failed, since that call is then skipped.
    """
    trial_id: str
    decision: Literal["eligible", "ineligible"]
    score: float
    inclusion: list[CriterionJudgment] = []
    exclusion: list[CriterionJudgment] = []


# --- Text preparation --------------------------------------------------------

# Chunks that are not criteria: placeholders and bare section titles
NON_CRITERIA = {"-", "none", "not specified", "no eligibility criteria", "other",
                "inclusion criteria", "exclusion criteria"}
HEADER_MAX_LENGTH = 80


def is_header(chunk: str) -> bool:
    """A section header such as "PATIENT CHARACTERISTICS:" or "Allowed:": short, ends with ":"."""
    return chunk.endswith(":") and len(chunk) < HEADER_MAX_LENGTH and "\n" not in chunk


def split_criteria(criteria: str) -> list[str]:
    """Split criteria text into criteria on blank lines.

    Section headers are not criteria, so the model can't label them: each header is put in
    front of every criterion under it, as context ("Allowed: concurrent radiotherapy").
    Consecutive headers are joined ("PATIENT CHARACTERISTICS: Renal: ..."); a header after a
    criterion starts a new section. Placeholders ("Not specified", "None") are dropped.
    """
    result = []
    headers: list[str] = []
    previous_was_header = False
    for chunk in (c.strip() for c in criteria.split("\n\n")):
        if not chunk or chunk.rstrip(".:").strip().lower() in NON_CRITERIA:
            continue
        if is_header(chunk):
            headers = headers + [chunk] if previous_was_header else [chunk]
            previous_was_header = True
            continue
        previous_was_header = False
        result.append(" ".join([*headers, chunk]))
    return result


def split_note(note: str) -> list[str]:
    """Split the patient note into sentences, so the model can cite them as evidence by id."""
    return sent_tokenize(note)


def format_lines(lines: list[str]) -> str:
    """Number the lines from 0, one per line: the ids the model refers to."""
    return "\n".join(f"{i}. {s}" for i, s in enumerate(lines))


# --- LLM evaluation ----------------------------------------------------------

def validate_results(
    results: list[CriterionResult], n_criteria: int, n_sentences: int
) -> list[str]:
    """Check criterion ids and evidence ids. Return a list of error messages; empty means valid."""
    errors = []

    c_expected = set(range(n_criteria))
    c_got = [r.criterion_id for r in results]

    missing = c_expected - set(c_got)  # ids the model skipped
    extra = set(c_got) - c_expected  # ids that don't exist
    duplicate = {i for i, n in collections.Counter(c_got).items() if n > 1}

    if missing:
        errors.append(f"Criteria {missing} were not evaluated.")
    if extra:
        errors.append(f"{extra} are not criterion ids.")
    if duplicate:
        errors.append(f"Criteria {duplicate} are duplicated.")

    evidence = {i for r in results for i in r.evidence}
    bad = {i for i in evidence if not 0 <= i < n_sentences}
    if bad:
        errors.append(f"Sentence IDs {bad} are out of range.")

    return errors


def build_criteria_prompt(
    note: list[str], criteria: list[str], kind: Literal["inclusion", "exclusion"]
) -> str:
    """The prompt for one call: numbered note sentences, the kind, and numbered criteria."""
    return get_criteria_prompt(format_lines(note), kind, format_lines(criteria))


def cache_path(prompt: str, cache_model: str) -> Path:
    """Where the answer to this prompt is cached for this model.

    The prompt holds the note, criteria, kind and template, so any change to them is a new key.
    """
    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
    return CRITERIA_CACHE_DIR / cache_model / f"{prompt_sha}.json"


def evaluate_criteria(
    note: list[str],
    criteria: list[str],
    kind: Literal["inclusion", "exclusion"],
    llm,
    cache_model: str | None = None,
) -> list[CriterionResult]:
    """Label every criterion of one kind in a single LLM call, retrying once if the output is invalid.

    Invalid means wrong ids (validate_results) or output that doesn't parse at all (for example
    a result without a label). A missing criterion_id is filled in from the position. If the retry still doesn't parse, every criterion is labelled
    unknown, so one bad answer doesn't stop a run. Invalid answers are never cached.
    With cache_model set, results are cached per model, keyed by a hash of the full prompt.
    """
    prompt = build_criteria_prompt(note, criteria, kind)
    path = cache_path(prompt, cache_model) if cache_model else None
    if path and path.exists():
        return CriteriaResult.model_validate_json(path.read_text()).results  # cache hit

    extractor = llm.with_structured_output(CriteriaResult)

    def ask(text: str) -> tuple[list[CriterionResult] | None, list[str]]:
        """One call: (results, errors). results is None if the output couldn't be parsed."""
        try:
            response = extractor.invoke(text)
        except (ValidationError, OutputParserException) as e:
            # e.g. a result without a label: the parser fails before validate_results
            return None, [f"The output did not match the required format: {_first_line(e)}"]
        results = fill_missing_ids(response.results)
        return results, validate_results(results, len(criteria), len(note))

    results, errors = ask(prompt)
    if errors:
        logger.warning("Criteria output invalid on first try (%s): %s", kind, errors)
        # Each call is stateless: resend the full prompt, plus the errors and the rule to follow.
        retry_prompt = (
            prompt
            + "\n\nIMPORTANT: a previous answer to this task had these problems:\n"
            + "\n".join(f"- {e}" for e in errors)
            + f"\nReturn exactly one result for each criterion ID from 0 to {len(criteria) - 1}, "
            + "each with criterion_id, reason, evidence and label, "
            + f"and only cite sentence IDs from 0 to {len(note) - 1}."
        )
        results, errors = ask(retry_prompt)
        if errors:
            logger.warning(
                "Criteria output still invalid after retry (%s): %s", kind, errors
            )

    if results is None:
        # Two unparseable answers: don't crash the run, label every criterion unknown
        logger.warning("Criteria output unparseable twice (%s): all %d criteria set to unknown",
                       kind, len(criteria))
        return unknown_results(criteria)

    if path and not errors:  # never cache an invalid answer, so the next run can retry it
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(CriteriaResult(results=results).model_dump_json())

    return results


def unknown_results(criteria: list[str]) -> list[CriterionResult]:
    """Fallback when the model's output can't be used: every criterion unknown, no evidence."""
    return [CriterionResult(criterion_id=i, reason="Model output could not be parsed.",
                            evidence=[], label="unknown")
            for i in range(len(criteria))]


def _first_line(error: Exception) -> str:
    """A short error message for the retry prompt (Pydantic errors span several lines)."""
    lines = str(error).strip().splitlines()
    return " ".join(lines[:3])


# --- Trial scoring -----------------------------------------------------------

def score_trial(
    inc: list[CriterionResult], exc: list[CriterionResult]
) -> tuple[str, float]:
    """Turn criterion labels into (decision, score). Deterministic: no LLM involved.

    Ineligible if any inclusion criterion is false or any exclusion criterion is true.
    Otherwise the score is the share of applicable inclusion criteria that are true,
    minus 0.05 per unknown. A trial with no inclusion criteria is eligible with score 0:
    nothing is required, but nothing matched either.
    """
    decision = "eligible"
    score = 0.0
    if inc:
        il = [i.label for i in inc]
        if "false" in il:
            decision = "ineligible"
        else:
            applicable = len(il) - il.count("not applicable")
            share = il.count("true") / applicable if applicable else 0.0
            score = share - 0.05 * il.count("unknown")

    if exc and decision == "eligible":
        el = [i.label for i in exc]
        if "true" in el:  # an exclusion criterion that holds excludes the patient
            decision = "ineligible"
            score = 0.0

    return decision, score


def rank_trials(retrieved_ids: list[str], scores: list[TrialScore]) -> list[str]:
    """Final ranking of every retrieved trial, from criterion scores and retrieval order.

    Three groups: eligible trials by score (highest first), then trials that were not
    scored (beyond the top K), then ineligible trials. Within a group, and for equal
    scores, retrieval order is kept: sorted() is stable and retrieved_ids is in that order.
    """
    by_id = {s.trial_id: s for s in scores}

    def key(trial_id: str) -> tuple[int, float]:
        s = by_id.get(trial_id)
        if s is None:
            return (1, 0.0)
        if s.decision == "eligible":
            return (0, -s.score)
        return (2, 0.0)

    return sorted(retrieved_ids, key=key)


def judge_criteria(
    criteria: list[str], results: list[CriterionResult]
) -> list[CriterionJudgment]:
    """Pair each criterion's text with its result, matched by id.

    evaluate_criteria can return results with wrong ids (still invalid after the retry): ids that
    don't exist are ignored, and a criterion with no result is unknown.
    """
    by_id = {r.criterion_id: r for r in results}
    judgments = []
    for i, criterion in enumerate(criteria):
        r = by_id.get(i)
        judgments.append(CriterionJudgment(
            criterion=criterion,
            label=r.label if r else "unknown",
            reason=r.reason if r else "Not evaluated.",
        ))
    return judgments


def match_trial(note: str, trial: Trial, llm, cache_model: str | None = None) -> TrialScore:
    """Evaluate one trial for one patient: inclusion call, exclusion call if still needed, then score."""
    inclusion = split_criteria(trial.inclusion)
    exclusion = split_criteria(trial.exclusion)
    note_sentences = split_note(note)

    inc_eval, exc_eval = [], []
    if inclusion:
        inc_eval = evaluate_criteria(note_sentences, inclusion, "inclusion", llm, cache_model)

    # Skip the exclusion call if an inclusion criterion already failed: the trial is out anyway.
    if exclusion and not any(r.label == "false" for r in inc_eval):
        exc_eval = evaluate_criteria(note_sentences, exclusion, "exclusion", llm, cache_model)

    decision, score = score_trial(inc_eval, exc_eval)
    return TrialScore(
        trial_id=trial.id,
        decision=decision,
        score=score,
        inclusion=judge_criteria(inclusion, inc_eval) if inc_eval else [],
        exclusion=judge_criteria(exclusion, exc_eval) if exc_eval else [],
    )


def estimate_calls(note: str, trial: Trial, cache_model: str | None) -> int:
    """Upper bound on the LLM calls match_trial would make for this pair, given the cache.

    Counts the inclusion call and the exclusion call that aren't cached. If the inclusion
    answer is cached, it is read to see whether the exclusion call would be skipped. Retries
    of invalid outputs are not counted.
    """
    inclusion = split_criteria(trial.inclusion)
    exclusion = split_criteria(trial.exclusion)
    note_sentences = split_note(note)

    def cached(criteria, kind) -> Path | None:
        if not cache_model:
            return None
        path = cache_path(build_criteria_prompt(note_sentences, criteria, kind), cache_model)
        return path if path.exists() else None

    calls = 0
    if inclusion:
        inc_path = cached(inclusion, "inclusion")
        if inc_path is None:
            calls += 1
        else:
            inc_eval = CriteriaResult.model_validate_json(inc_path.read_text()).results
            if any(r.label == "false" for r in inc_eval):
                return calls  # exclusion call skipped
    if exclusion and cached(exclusion, "exclusion") is None:
        calls += 1
    return calls


def match_trials(
    note: str, trials: list[Trial], llm, cache_model: str | None = None, max_workers: int = 10
) -> list[TrialScore]:
    """Run match_trial on many trials at once, in threads. Results are in the same order as trials.

    Threads suit this work: each call mostly waits on the API, which releases the GIL. The two
    calls within one trial stay sequential, since the exclusion call depends on the inclusion one.
    An exception in any trial is raised here, when its result is collected.
    """
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(lambda trial: match_trial(note, trial, llm, cache_model), trials))
