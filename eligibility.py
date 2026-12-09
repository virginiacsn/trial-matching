"""Criterion-level eligibility (Track A, step 3): label each criterion with an LLM, then score the trial."""

import collections
import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from nltk import sent_tokenize
from pydantic import BaseModel

from config import CRITERIA_CACHE_DIR
from data_loader import Trial
from prompts import get_criteria_prompt

logger = logging.getLogger(__name__)


# --- Data models -------------------------------------------------------------

CriterionLabel = Literal["true", "false", "unknown", "not applicable"]


class CriterionResult(BaseModel):
    """The model's verdict on one criterion. Field order matters: the model writes reason before label."""
    criterion_id: int
    reason: str  # 1-2 lines; written before the label
    evidence: list[int]  # patient sentence ids
    label: CriterionLabel


class CriteriaResult(BaseModel):
    """All criterion verdicts from one LLM call (one trial, inclusion or exclusion)."""
    results: list[CriterionResult]


class TrialScore(BaseModel):
    """Final verdict for one trial: eligible trials are ranked by score, ineligible ones after them."""
    trial_id: str
    decision: Literal["eligible", "ineligible"]
    score: float


# --- Text preparation --------------------------------------------------------

def split_criteria(criteria: str) -> list[str]:
    """Split criteria text on blank lines (headers are already stripped by data_loader)."""
    return [c.strip() for c in criteria.split("\n\n") if c.strip()]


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


def evaluate_criteria(
    note: list[str],
    criteria: list[str],
    kind: Literal["inclusion", "exclusion"],
    llm,
    cache_model: str | None = None,
) -> list[CriterionResult]:
    """Label every criterion of one kind in a single LLM call, retrying once if the output is invalid.

    With cache_model set, results are cached per model, keyed by a hash of the full prompt.
    """
    note_str = format_lines(note)
    criteria_str = format_lines(criteria)

    prompt = get_criteria_prompt(note_str, kind, criteria_str)

    # The prompt holds the note, criteria, kind and template, so any change to them is a new key.
    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()

    path = CRITERIA_CACHE_DIR / cache_model / f"{prompt_sha}.json" if cache_model else None
    if path and path.exists():
        return CriteriaResult.model_validate_json(path.read_text()).results  # cache hit

    extractor = llm.with_structured_output(CriteriaResult)
    response = extractor.invoke(prompt)

    errors = validate_results(response.results, len(criteria), len(note))
    if errors:
        logger.warning("Criteria output invalid on first try (%s): %s", kind, errors)
        # Each call is stateless: resend the full prompt, plus the errors and the rule to follow.
        retry_prompt = (
            prompt
            + "\n\nIMPORTANT: a previous answer to this task had these problems:\n"
            + "\n".join(f"- {e}" for e in errors)
            + f"\nReturn exactly one result for each criterion ID from 0 to {len(criteria) - 1}, "
            + f"and only cite sentence IDs from 0 to {len(note) - 1}."
        )
        response = extractor.invoke(retry_prompt)
        errors = validate_results(response.results, len(criteria), len(note))
        if errors:
            logger.warning(
                "Criteria output still invalid after retry (%s): %s", kind, errors
            )

    if path and not errors:  # never cache an invalid answer, so the next run can retry it
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(CriteriaResult(results=response.results).model_dump_json())

    return response.results


# --- Trial scoring -----------------------------------------------------------

def score_trial(
    inc: list[CriterionResult], exc: list[CriterionResult]
) -> tuple[str, float]:
    """Turn criterion labels into (decision, score). Deterministic: no LLM involved.

    Ineligible if any inclusion criterion is false or any exclusion criterion is true.
    Otherwise the score is the share of applicable inclusion criteria that are true,
    minus 0.05 per unknown.
    """
    decision = "ineligible"
    score = 0.0
    if inc:
        il = [i.label for i in inc]
        if "false" not in il:
            decision = "eligible"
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
    return TrialScore(trial_id=trial.id, decision=decision, score=score)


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
