"""Loaders for the SIGIR trial-matching data: trials, patients, relevance labels and the dev/test split."""

from typing import Literal

from pydantic import BaseModel
import json, csv
from collections import defaultdict
import re
import random

from config import CORPUS_PATH, DEMOGRAPHICS_PATH, QUERIES_PATH, QRELS_PATH

SEED = 42
DEV_FRACTION = 0.31   # ≈ 18 of 58 patients, per docs/plan.md

# --- Trials ------------------------------------------------------------------

class Trial(BaseModel):
    """One clinical trial from the corpus, with cleaned eligibility text."""
    id: str
    title: str
    summary: str
    diseases: list[str]
    drugs: list[str]
    phase: str | None
    enrollment: int | None
    inclusion: str        # header stripped
    exclusion: str        # leading ": " stripped; "" if missing

# Headers to strip from the start of the criteria text (a few variants are left as-is)
INCL_HEADER = re.compile(r"^\s*inclusion\s+criteria\s*:\s*", re.IGNORECASE)
EXCL_HEADER = re.compile(r"^\s*(?:exclusion\s+criteria)?\s*:\s*", re.IGNORECASE)

def load_trials() -> dict[str, Trial]:
    """Load the trial corpus, keyed by trial ID (e.g. 'NCT00000408')."""
    trials = {}
    with open(CORPUS_PATH, "r") as f:
        for line in f:
            record = json.loads(line)
            
            tid = record['_id'] 
            mtd = record.get('metadata', {})
            incl = INCL_HEADER.sub("", mtd.get('inclusion_criteria', '')).strip()
            excl = EXCL_HEADER.sub("", mtd.get('exclusion_criteria', '')).strip()

            trial = Trial(
                id=tid,
                title=record.get('title', ''),
                summary=mtd.get('brief_summary', ''),
                diseases=mtd.get('diseases_list', []),
                drugs=mtd.get('drugs_list', []),
                phase=mtd.get('phase') or None,             # '' -> None
                enrollment=mtd.get('enrollment') or None,   # '' -> None; Pydantic parses '60.0' -> 60
                inclusion=incl,
                exclusion=excl,
                )
            trials[tid] = trial
    return trials
            

# --- Trial age and sex eligibility ------------------------------------------

class TrialDemographics(BaseModel):
    """Age (in years) and sex eligibility of one trial, from ClinicalTrials.gov (demographics.py).

    No minimum age is stored as 0 and no maximum as 999, so every trial has both bounds.
    """
    min_age: float
    max_age: float
    sex: Literal["ALL", "FEMALE", "MALE"]

    def allows(self, age: float | None, sex: str | None) -> bool:
        """Whether a patient passes the trial's age and sex limits. Bounds are inclusive.

        Unknown age or sex (None) never excludes: the filter only removes trials the patient
        is known to fall outside of.
        """
        if age is not None and not (self.min_age <= age <= self.max_age):
            return False
        if sex is not None and self.sex != "ALL" and self.sex != sex:
            return False
        return True


def load_demographics() -> dict[str, TrialDemographics]:
    """Load the age and sex limits of each trial, keyed by trial ID."""
    demographics = {}
    with open(DEMOGRAPHICS_PATH, "r") as f:
        for line in f:
            record = json.loads(line)
            demographics[record["id"]] = TrialDemographics(
                min_age=record["min_age"], max_age=record["max_age"], sex=record["sex"]
            )
    return demographics


def filter_by_demographics(
    trial_ids: list[str], demographics: dict[str, TrialDemographics],
    age: float | None, sex: str | None,
) -> list[str]:
    """Keep the trials whose age and sex limits allow the patient, order kept.

    Trials missing from demographics are kept: no data is not a reason to exclude.
    """
    return [tid for tid in trial_ids
            if tid not in demographics or demographics[tid].allows(age, sex)]


# --- Patients and relevance labels -------------------------------------------

def load_patients() -> dict[str, str]:              
    """Load patient notes, keyed by patient ID (e.g. 'sigir-20141')."""
    patients = {}
    with open(QUERIES_PATH, "r") as f:
        for line in f:
            record = json.loads(line)
            patients[record["_id"]] = record["text"]
    return patients

def load_qrels() -> dict[str, dict[str, int]]:      
    """Load relevance labels for each (patient, trial) pair: 0, 1 or 2 (higher = more relevant)."""
    qrels = defaultdict(dict)
    with open(QRELS_PATH, "r", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for line in reader:
            patient = line["query-id"]
            trial = line["corpus-id"]
            score = int(line["score"])
            qrels[patient][trial] = score
    return dict(qrels)


# --- Dev/test split ----------------------------------------------------------

def patient_split() -> tuple[list[str], list[str]]:  
    """Split the labelled patients into (dev, test), stratified by year and reproducible."""
    # 1. Group the evaluable patients by year
    by_year: dict[str, list[str]] = {}
    for pid in load_qrels():
        year = pid.split("-")[1][:4]          # 'sigir-201410' -> '2014'
        by_year.setdefault(year, []).append(pid)

    # 2. Shuffle and slice each year separately (stratification)
    rng = random.Random(SEED)
    dev, test = [], []
    for year in sorted(by_year):
        ids = sorted(by_year[year])           # fixed input order
        rng.shuffle(ids)                      # in place, returns None
        n_dev = round(len(ids) * DEV_FRACTION)
        dev.extend(ids[:n_dev])
        test.extend(ids[n_dev:])

    return sorted(dev), sorted(test)