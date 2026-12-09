import pytest

from data_loader import (TrialDemographics, filter_by_demographics, load_demographics,
                         load_qrels, load_trials, patient_split)


# --- Trial field cleaning (on real corpus trials) ----------------------------


@pytest.fixture(scope="module")  # load the corpus once for all tests in this file
def trials():
    return load_trials()


def test_inclusion_header_stripped(trials):
    # Raw text: "inclusion criteria: \n\n Subject voluntarily ..."
    assert trials["NCT00995306"].inclusion.startswith("Subject voluntarily")


def test_exclusion_colon_prefix_stripped(trials):
    # Raw text: ": \n\n Presence of tendonitis ..."
    assert trials["NCT00995306"].exclusion.startswith("Presence of tendonitis")


def test_missing_exclusion_is_empty_string(trials):
    assert trials["NCT00006055"].exclusion == ""


def test_empty_phase_is_none_and_enrollment_is_int(trials):
    trial = trials["NCT00006055"]
    assert trial.phase is None
    assert trial.enrollment == 10  # raw value is the string '10.0'


# --- Dev/test split ----------------------------------------------------------


def test_split_is_disjoint_complete_and_reproducible():
    dev, test = patient_split()
    assert not set(dev) & set(test)
    assert len(dev) + len(test) == len(load_qrels())
    assert (dev, test) == patient_split()


# --- Trial demographics and the age/sex filter -------------------------------

ADULT_WOMEN = TrialDemographics(min_age=18, max_age=55, sex="FEMALE")


@pytest.mark.parametrize("age, sex, allowed", [
    (18, "FEMALE", True),      # bounds are inclusive
    (55, "FEMALE", True),
    (17.9, "FEMALE", False),
    (55.1, "FEMALE", False),
    (30, "MALE", False),       # single-sex trial
    (None, "FEMALE", True),    # unknown age: no age filter
    (30, None, True),          # unknown sex: no sex filter
    (None, None, True),
])
def test_trial_allows(age, sex, allowed):
    assert ADULT_WOMEN.allows(age, sex) is allowed


def test_trial_for_all_sexes_allows_either():
    trial = TrialDemographics(min_age=0, max_age=999, sex="ALL")
    assert trial.allows(40, "MALE") and trial.allows(40, "FEMALE")


def test_infant_age_in_years_against_a_months_limit():
    # A trial for 0-6 months is stored as 0-0.5 years; a 3-month-old is 0.25 years
    assert TrialDemographics(min_age=0, max_age=0.5, sex="ALL").allows(0.25, None)


def test_filter_keeps_order_and_unknown_trials():
    demographics = {"A": ADULT_WOMEN, "B": TrialDemographics(min_age=0, max_age=999, sex="ALL")}
    assert filter_by_demographics(["B", "X", "A"], demographics, 30, "MALE") == ["B", "X"]


def test_demographics_cover_the_corpus(trials):
    assert set(load_demographics()) == set(trials)
