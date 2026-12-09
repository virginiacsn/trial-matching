"""Fetch age and sex eligibility for the SIGIR trials from ClinicalTrials.gov.

SIGIR's corpus has no structured age or sex fields, so this looks them up once by NCT id
and saves them to data/sigir/trial_demographics.jsonl (plan, step B2 option b).

Run from the repo root:
    python demographics.py
"""

import json
import time

import requests

from config import CORPUS_PATH, CTGOV_API_URL, DEMOGRAPHICS_PATH

BATCH_SIZE = 100          # ids per request; keeps the URL short
PAUSE_SECONDS = 0.5       # between requests, to stay well under the API's rate limit
MAX_RETRIES = 3

UNITS_PER_YEAR = {"year": 1, "month": 12, "week": 52, "day": 365, "hour": 8760, "minute": 525600}


def to_years(number: float, unit: str) -> float | None:
    """Convert an age in any unit ("years", "Months", "day", ...) to years. None if the unit is unknown.

    Shared by trials (this module) and patients (keywords.py), so both use the same conversion.
    """
    unit = unit.lower().rstrip("s")
    if unit not in UNITS_PER_YEAR:
        return None
    return round(float(number) / UNITS_PER_YEAR[unit], 2)


def age_to_years(age, default):
    """Convert a ClinicalTrials.gov age such as "18 Years" or "6 Months" to years."""
    if not age:
        return default
    number, unit = age.split()
    years = to_years(float(number), unit)
    return default if years is None else years


def load_trial_ids():
    with open(CORPUS_PATH) as f:
        return [json.loads(line)["_id"] for line in f if line.strip()]


def fetch_batch(ids):
    """Return the studies for a batch of ids, retrying on network or server errors."""
    params = {
        "filter.ids": ",".join(ids),
        "fields": "NCTId,NCTIdAlias,MinimumAge,MaximumAge,Sex",
        "pageSize": len(ids),
    }
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(CTGOV_API_URL, params=params, timeout=30)
            r.raise_for_status()
            return r.json().get("studies", [])
        except requests.RequestException as e:
            if attempt == MAX_RETRIES:
                raise
            print(f"  retrying after error: {e}")
            time.sleep(2 ** attempt)


def parse_study(study):
    p = study["protocolSection"]
    ident = p["identificationModule"]
    e = p.get("eligibilityModule", {})
    return {
        "nct_id": ident["nctId"],
        "aliases": ident.get("nctIdAliases", []),
        "min_age_raw": e.get("minimumAge"),
        "max_age_raw": e.get("maximumAge"),
        "min_age": age_to_years(e.get("minimumAge"), 0),
        "max_age": age_to_years(e.get("maximumAge"), 999),
        "sex": e.get("sex", "ALL"),
    }


def fetch_demographics(trial_ids):
    """Map each SIGIR id to its demographics. Ids the API doesn't return are left out."""
    wanted = set(trial_ids)
    found = {}
    for i in range(0, len(trial_ids), BATCH_SIZE):
        batch = trial_ids[i:i + BATCH_SIZE]
        for study in fetch_batch(batch):
            record = parse_study(study)
            # A trial registered under an old id is returned under its current one
            for trial_id in [record["nct_id"], *record["aliases"]]:
                if trial_id in wanted:
                    found[trial_id] = record
        print(f"{min(i + BATCH_SIZE, len(trial_ids))}/{len(trial_ids)} ids requested, "
              f"{len(found)} found")
        time.sleep(PAUSE_SECONDS)
    return found


if __name__ == "__main__":
    trial_ids = load_trial_ids()
    print(f"Fetching demographics for {len(trial_ids)} SIGIR trials...")
    found = fetch_demographics(trial_ids)

    with open(DEMOGRAPHICS_PATH, "w") as f:
        for trial_id in trial_ids:
            if trial_id in found:
                record = found[trial_id]
                f.write(json.dumps({
                    "id": trial_id,
                    "current_nct_id": record["nct_id"],
                    "min_age": record["min_age"],
                    "max_age": record["max_age"],
                    "sex": record["sex"],
                    "min_age_raw": record["min_age_raw"],
                    "max_age_raw": record["max_age_raw"],
                }) + "\n")

    missing = [t for t in trial_ids if t not in found]
    print(f"Saved {len(found)} trials to {DEMOGRAPHICS_PATH}")
    if missing:
        print(f"{len(missing)} not found on ClinicalTrials.gov: {', '.join(missing[:20])}"
              + (" ..." if len(missing) > 20 else ""))
