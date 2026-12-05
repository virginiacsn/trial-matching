from langchain.tools import tool

import chromadb
from config import CHROMA_PATH, COLLECTION_NAME, CTGOV_API_URL, DEFAULT_N_RESULTS, MAX_LOCATIONS
from embedding import embedding_function
from pydantic import BaseModel, Field
from typing import Literal, Optional

import requests

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_function
)



# --- Tool: get_matching_trials -----------------------------------------------

class PatientData(BaseModel):
    age: int | None = Field(None, description="Patient age in years")
    sex: Literal["FEMALE", "MALE"] | None = Field(None, description="Patient sex. Mapping may be needed, ex. Mother -> FEMALE, M -> MALE")
    clinical_info: str = Field(description="Clinical information")

class ClinicalTrial(BaseModel):
    id: str
    title: str = Field(description="Full clinical trial title")
    condition: str = Field(description="List of conditions the clinical trial is for")
    inclusion: str = Field(description="Inclusion criteria")
    exclusion: str = Field(description="Exclusion criteria")


@tool(parse_docstring=True)
def get_matching_trials(patient: PatientData, n_results: int = DEFAULT_N_RESULTS) -> list[ClinicalTrial]:
    """Search for clinical trials a patient could be eligible for.

    Use this when the user describes a patient (a clinical note, a description, or a
    patient or caregiver describing themselves or a relative). The database only contains
    recruiting interventional cancer trials in the United States. Trials are pre-filtered
    by age and sex, then ranked by similarity to the clinical information, so every result
    still needs its inclusion and exclusion criteria checked against the patient.

    Args:
        patient: Patient age, sex and clinical information extracted from the user's message.
        n_results: Number of trials to retrieve.

    Returns:
        Trials with id, title, conditions, inclusion and exclusion criteria.
        An empty list if no trial matches the age and sex filters.
    """

    context_data = get_context(patient, collection, n_results)
    matching_trials = []
    if not context_data:
        return matching_trials
    for item in context_data:
        trial = ClinicalTrial(
            id=item.get('id', 'N/A'),
            title=item.get('title', 'N/A'),
            condition=item.get('condition', 'N/A'),
            inclusion=item.get('inclusion', 'N/A'),
            exclusion=item.get('exclusion', 'N/A'),
        )
        matching_trials.append(trial)
    return matching_trials


def get_context_data(query: str, collection: chromadb.api.models.Collection, n_results: int,
                     where: dict = None):
    kwargs = dict(query_texts=[query], n_results=n_results)
    if where:
        kwargs['where'] = where
    results = collection.query(**kwargs)
    context_data = []
    for idx in range(len(results['ids'][0])):
        details = dict(results['metadatas'][0][idx])
        details['id'] = results['ids'][0][idx]
        context_data.append(details)
    return context_data


def get_context(patient: PatientData, collection:chromadb.api.models.Collection, n_results: int):
    metadata_filter = []
    if patient.age is not None:
        metadata_filter.append({"min_age": {"$lte": patient.age}})
        metadata_filter.append({"max_age": {"$gte": patient.age}})
    if patient.sex is not None:
        metadata_filter.append({"sex": {"$in": [patient.sex, "ALL"]}})

    where = None
    if len(metadata_filter) == 1:
        where = metadata_filter[0]
    elif len(metadata_filter) > 1:
        where = {"$and": metadata_filter}

    context_data = get_context_data(
        patient.clinical_info, 
        collection, 
        n_results, 
        where=where
        )
    return context_data


# --- Tool: get_clinical_trial ------------------------------------------------

class TrialData(BaseModel):
    id: str
    title: str
    sponsor: Optional[str] = None
    status: Optional[str] = None
    locations: list[str] = []       
    n_us_locations: int = 0          
    other_countries: list[str] = []   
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
    """Get the full details of one clinical trial from ClinicalTrials.gov.

    Use this when the user gives an NCT number or asks for more about a trial shown
    earlier in the conversation (e.g. "tell me more about the second one"); take the id
    from the earlier results in that case.

    Args:
        trial_id: ClinicalTrials.gov id: "NCT" followed by 8 digits (e.g. "NCT05534438").

    Returns:
        Sponsor, status, phase, up to 10 US sites (with the total US site count and other
        countries with sites), dates, design, enrollment, arm groups, interventions
        and primary outcomes. None if no trial with that id has a site in the United States.
    """

    r = requests.get(
        CTGOV_API_URL,
        params={
            "query.locn": "United States",
            "filter.ids": trial_id,
            "fields": "NCTId,BriefTitle,StatusModule,DesignModule,ArmsInterventionsModule,"
                      "OutcomesModule,SponsorCollaboratorsModule,LocationCity,LocationState,LocationCountry",
        },
    ).json()

    studies = r.get("studies", [])
    if not studies:
        return None
    trial = parse_trial(studies[0])
    return trial



def parse_locations(locs: list[dict]) -> tuple[list[str], int, list[str]]:
    """Split trial sites into US sites ("City, State", capped at MAX_LOCATIONS),
    the total number of US sites, and the other countries with sites."""
    us_sites = set()
    other_countries = set()
    for loc in locs:
        country = loc.get("country")
        city = loc.get("city")
        if country == "United States":
            if city:
                state = loc.get("state")
                us_sites.add(f"{city}, {state}" if state else city)
        elif country:
            other_countries.add(country)
    us_sites = sorted(us_sites)
    return us_sites[:MAX_LOCATIONS], len(us_sites), sorted(other_countries)


def parse_trial(trial: dict) -> TrialData:
    p = trial["protocolSection"]
    ident = p["identificationModule"]
    status = p.get("statusModule", {})
    design = p.get("designModule", {})
    arms = p.get("armsInterventionsModule", {})
    outcomes = p.get("outcomesModule", {})
    sponsor = p.get("sponsorCollaboratorsModule", {})
    locs = p.get("contactsLocationsModule", {}).get("locations", [])
    us_locations, n_us_locations, other_countries = parse_locations(locs)

    trial_data = TrialData(
        id=ident["nctId"],
        title=ident["briefTitle"],
        sponsor=sponsor.get("leadSponsor", {}).get("name"),
        status=status.get("overallStatus"),
        locations=us_locations,
        n_us_locations=n_us_locations,
        other_countries=other_countries,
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
