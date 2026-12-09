from langchain.tools import tool

from config import CTGOV_API_URL, DEFAULT_N_RESULTS, MAX_SITES
from pydantic import BaseModel, Field
from typing import Optional

import requests


# --- Tool: get_matching_trials -----------------------------------------------

class ClinicalTrial(BaseModel):
    id: str
    title: str = Field(description="Full clinical trial title")
    condition: str = Field(description="List of conditions the clinical trial is for")
    inclusion: str = Field(description="Inclusion criteria")
    exclusion: str = Field(description="Exclusion criteria")


@tool(parse_docstring=True)
def get_matching_trials(patient_description: str, n_results: int = DEFAULT_N_RESULTS) -> list[ClinicalTrial]:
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
        Trials with id, title, conditions, inclusion and exclusion criteria.
        An empty list if no trial matches.
    """

    # Stopgap: the Chroma search is gone and the SIGIR pipeline isn't wired in yet (plan.md B1).
    # Raising makes ToolNode return the error to the agent, instead of a silent empty result.
    raise NotImplementedError("Trial matching is being moved to the SIGIR pipeline (plan.md B1).")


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
def get_clinical_trial(trial_id: str) -> Optional[TrialData]:
    """Get the full details of one clinical trial from ClinicalTrials.gov, as listed there today.

    Use this when the user gives an NCT number or asks for more about a trial shown
    earlier in the conversation (e.g. "tell me more about the second one"); take the id
    from the earlier results in that case.

    Args:
        trial_id: ClinicalTrials.gov id: "NCT" followed by 8 digits (e.g. "NCT00995306").

    Returns:
        Sponsor, current status, phase, countries with their number of sites, up to 20
        sites ("Facility, City, State, Country") with the total number of sites, dates, design,
        enrollment, arm groups, interventions and primary outcomes. The status is the trial's current status on ClinicalTrials.gov,
        which may differ from when the trial was added to the database. None if no trial
        with that id exists.
    """

    r = requests.get(
        CTGOV_API_URL,
        params={
            "filter.ids": trial_id,
            "fields": "NCTId,BriefTitle,StatusModule,DesignModule,ArmsInterventionsModule,"
                      "OutcomesModule,SponsorCollaboratorsModule,LocationFacility,LocationCity,LocationState,LocationCountry",
        },
    ).json()

    studies = r.get("studies", [])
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
