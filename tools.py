import logging
import re
from functools import lru_cache

from langchain.tools import tool

from config import (
    CRITERIA_MODEL,
    CTGOV_API_URL,
    CTGOV_TIMEOUT_SECONDS,
    DEFAULT_N_RESULTS,
    MAX_SITES,
    TOP_K,
    get_llm,
)
from data_loader import (
    Trial,
    TrialDemographics,
    filter_by_demographics,
    load_demographics,
    load_trials,
)
from eligibility import CriterionJudgment, TrialScore, match_trials, rank_trials, split_note
from keywords import PatientKeywords, extract_keywords
from retrieval import BM25Retriever, MedCPTRetriever, Retriever, retrieve
from pydantic import BaseModel
from typing import Optional

import requests

logger = logging.getLogger(__name__)

NCT_ID = re.compile(r"NCT[0-9]{8}")
DESCRIPTION_SENTENCES = 2   # sentences of the trial summary shown for each match


# --- Tool: get_matching_trials -----------------------------------------------

@lru_cache(maxsize=1)
def load_search_data() -> tuple[dict[str, Trial], dict[str, TrialDemographics], list[Retriever]]:
    """The trials, their age and sex limits, and the retrievers. Slow, so loaded once, on first use."""
    trials = load_trials()
    retrievers = [BM25Retriever(trials), MedCPTRetriever(trials)]
    return trials, load_demographics(), retrievers


def find_candidates(
    patient: PatientKeywords,
    trials: dict[str, Trial],
    retrievers: list[Retriever],
    demographics: dict[str, TrialDemographics],
    k: int = TOP_K,
) -> list[Trial]:
    """The k trials to send to criterion matching, best first. No LLM calls.

    Filters on age and sex before cutting to k, so out-of-range trials don't use up places.
    """
    retrieved = retrieve(patient.keywords, retrievers, k=len(trials))
    ids = [trial_id for trial_id, _ in retrieved]
    allowed = filter_by_demographics(ids, demographics, patient.age_years, patient.sex)
    return [trials[trial_id] for trial_id in allowed[:k]]


def select_matches(
    note: str, candidates: list[Trial], llm, n_results: int = DEFAULT_N_RESULTS
) -> list[tuple[Trial, TrialScore]]:
    """The top n_results eligible trials for the patient, best first, each with its score and labels.

    Fewer, or an empty list, if not enough candidates are eligible. Calls the LLM up to twice
    per candidate (plus retries). Answers aren't cached, since the note is what a user typed.
    """
    scores = match_trials(note, candidates, llm)
    ranked = rank_trials([trial.id for trial in candidates], scores)

    by_id = {trial.id: trial for trial in candidates}
    eligible = {s.trial_id: s for s in scores if s.decision == "eligible"}
    matches = [(by_id[trial_id], eligible[trial_id]) for trial_id in ranked if trial_id in eligible]
    return matches[:n_results]


def clean_line(text: str) -> str:
    """Corpus text as one line of markdown: no line breaks ("~" in summaries), list marks or quote marks."""
    text = " ".join(text.replace("~", " ").split())
    text = re.sub(r"^[-*•]\s+", "", text)
    return re.sub(r"^([>#])", r"\\\1", text)  # "> 18 years" would show as a quote


def render_criteria(
    heading: str, confirmed: str, confirmed_label: str, judgments: list[CriterionJudgment]
) -> str:
    """One criteria section as markdown: the confirmed criteria with reasons, then the unknown ones.

    confirmed is the name of the first list, for criteria labelled confirmed_label. Criteria that
    are not applicable are left out.
    """
    known = [f"- {clean_line(j.criterion).rstrip(' .;:')}: {clean_line(j.reason)}"
             for j in judgments if j.label == confirmed_label]
    unknown = [f"- {clean_line(j.criterion)}" for j in judgments if j.label == "unknown"]
    return "\n".join([
        f"**{heading}:**",
        "",
        f"{confirmed}:",
        *(known or ["- None"]),
        "",
        "Needs more information:",
        *(unknown or ["- None"]),
    ])


def render_trial(trial: Trial, score: TrialScore) -> str:
    """One matching trial as markdown, ready to show to the user. Same structure for every trial."""
    sentences = split_note(clean_line(trial.summary))[:DESCRIPTION_SENTENCES]
    unknown = any(j.label == "unknown" for j in score.inclusion + score.exclusion)
    return "\n\n".join([
        f"### {clean_line(trial.title)} ({trial.id})",
        f"**Description:** {' '.join(sentences) or 'Not available.'}",
        render_criteria("Inclusion criteria", "Met", "true", score.inclusion),
        render_criteria("Exclusion criteria", "Ruled out", "false", score.exclusion),
        f"**Conclusion:** {'Potentially eligible' if unknown else 'Eligible'}",
    ])


@tool(parse_docstring=True)
def get_matching_trials(patient_description: str, n_results: int = DEFAULT_N_RESULTS) -> str:
    """Search for clinical trials a patient could be eligible for.

    Use this when the user describes a patient (a clinical note, a description, or a
    patient or caregiver describing themselves or a relative). The database is a fixed
    benchmark collection of about 3,600 trials for any condition, registered before about
    2016: most are no longer recruiting, and it has no locations. Age and sex are read from
    the description and used to drop trials the patient is outside of; if either is not
    given, trials are not filtered on it.

    Args:
        patient_description: Everything known about the patient, in plain text: age, sex,
            conditions, findings, treatments, and details from earlier turns of the conversation.
        n_results: Number of trials to retrieve.

    Returns:
        Trials the patient is not ruled out of, best match first, as markdown blocks ready to
        show, separated by "---". Each has the trial's title and id, a description, the inclusion
        and exclusion criteria already checked against the patient, and a conclusion. If no
        trial matches, a message saying so.
    """
    trials, demographics, retrievers = load_search_data()

    patient = extract_keywords(patient_description)
    candidates = find_candidates(patient, trials, retrievers, demographics)
    matches = select_matches(patient_description, candidates, get_llm(CRITERIA_MODEL), n_results)

    if not matches:
        return "No matching trials found."
    return "\n\n---\n\n".join(render_trial(trial, score) for trial, score in matches)


# --- Tool: get_clinical_trial ------------------------------------------------

class TrialData(BaseModel):
    id: str
    title: str
    sponsor: Optional[str] = None
    status: Optional[str] = None
    sites: list[str] = []
    n_sites: int = 0
    countries: dict[str, int] = {}
    phases: list[str] = []
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    study_type: Optional[str] = None
    design_info: dict = {}     
    enrollment: Optional[int] = None
    arm_groups: list[dict] = []
    interventions: list[dict] = []
    primary_outcomes: list[str] = []

@tool(parse_docstring=True)
def get_clinical_trial(trial_id: str) -> TrialData | str | None:
    """Get the full details of one clinical trial from ClinicalTrials.gov, as listed there today.

    Use this when the user gives an NCT number or asks for more about a trial shown
    earlier in the conversation (e.g. "tell me more about the second one"); take the id
    from the earlier results in that case.

    Args:
        trial_id: ClinicalTrials.gov id: "NCT" followed by 8 digits.

    Returns:
        Sponsor, current status, phase, countries with their number of sites, up to 20
        sites ("Facility, City, State, Country") with the total number of sites, dates, design,
        enrollment, arm groups, interventions and primary outcomes. The status is the trial's current status on ClinicalTrials.gov,
        which may differ from when the trial was added to the database. None if no trial
        with that id exists. A message explaining the problem if the id is not valid or
        ClinicalTrials.gov can't be reached.
    """
    # The API pads short ids ("NCT123" returns NCT00000123, another trial), so check the format first
    trial_id = trial_id.strip().upper()
    if not NCT_ID.fullmatch(trial_id):
        return f'"{trial_id}" is not a valid trial id: it must be "NCT" followed by 8 digits.'

    try:
        r = requests.get(
            CTGOV_API_URL,
            params={
                "filter.ids": trial_id,
                "fields": "NCTId,BriefTitle,StatusModule,DesignModule,ArmsInterventionsModule,"
                          "OutcomesModule,SponsorCollaboratorsModule,LocationFacility,LocationCity,LocationState,LocationCountry",
            },
            timeout=CTGOV_TIMEOUT_SECONDS,
        )
        r.raise_for_status()
        studies = r.json().get("studies", [])
    except requests.RequestException as e:  # includes timeouts, HTTP errors and invalid JSON
        logger.warning("ClinicalTrials.gov request failed for %s: %s", trial_id, e)
        return "ClinicalTrials.gov could not be reached. The trial may exist: try again later."

    if not studies:
        return None
    trial = parse_trial(studies[0])
    return trial



def parse_locations(locs: list[dict]) -> tuple[list[str], int, dict[str, int]]:
    """Summarize trial sites.

    Returns the sites as "Facility, City, State, Country" (missing parts omitted,
    duplicates merged, capped at MAX_SITES), the total number of unique sites, and each
    country's number of unique sites, most sites first.
    """
    sites = set()
    countries = {}
    for loc in locs:
        country = loc.get("country")
        if not country:
            continue
        parts = [loc.get("facility"), loc.get("city"), loc.get("state"), country]
        site = ", ".join(part for part in parts if part)
        if site in sites:
            continue
        sites.add(site)
        countries[country] = countries.get(country, 0) + 1
    n_sites = len(sites)
    countries = dict(sorted(countries.items(), key=lambda item: (-item[1], item[0])))
    return sorted(sites)[:MAX_SITES], n_sites, countries


def parse_trial(trial: dict) -> TrialData:
    p = trial["protocolSection"]
    ident = p["identificationModule"]
    status = p.get("statusModule", {})
    design = p.get("designModule", {})
    arms = p.get("armsInterventionsModule", {})
    outcomes = p.get("outcomesModule", {})
    sponsor = p.get("sponsorCollaboratorsModule", {})
    locs = p.get("contactsLocationsModule", {}).get("locations", [])
    sites, n_sites, countries = parse_locations(locs)

    trial_data = TrialData(
        id=ident["nctId"],
        title=ident["briefTitle"],
        sponsor=sponsor.get("leadSponsor", {}).get("name"),
        status=status.get("overallStatus"),
        sites=sites,
        n_sites=n_sites,
        countries=countries,
        phases=design.get("phases", []),
        start_date=status.get("startDateStruct", {}).get("date"),
        end_date=status.get("completionDateStruct", {}).get("date"),
        study_type=design.get("studyType"),
        design_info=design.get("designInfo", {}),
        enrollment=design.get("enrollmentInfo", {}).get("count"),
        arm_groups=arms.get("armGroups", []),
        interventions=arms.get("interventions", []),
        primary_outcomes=[o["measure"] for o in outcomes.get("primaryOutcomes", [])],
    )
    return trial_data
