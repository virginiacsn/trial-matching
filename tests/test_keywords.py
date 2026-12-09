import pytest

from demographics import age_to_years, to_years
from keywords import PatientKeywords, clean_keywords


def test_strips_and_lowercases():
    assert clean_keywords(["  Chest Pain "]) == ["chest pain"]


def test_removes_duplicates_keeping_first_position():
    assert clean_keywords(["copd", "asthma", "COPD"]) == ["copd", "asthma"]


def test_drops_empty_and_whitespace_only():
    assert clean_keywords(["copd", "", "   ", "\n"]) == ["copd"]


def test_truncates_to_max_n():
    kws = [f"k{i}" for i in range(30)]
    assert clean_keywords(kws) == kws[:20]


# --- Age conversion (shared by patients and trials) --------------------------

@pytest.mark.parametrize("number, unit, years", [
    (58, "years", 58.0),
    (3, "months", 0.25),
    (6, "Months", 0.5),      # ClinicalTrials.gov capitalises units
    (2, "week", 0.04),       # singular works too
    (10, "days", 0.03),
])
def test_to_years(number, unit, years):
    assert to_years(number, unit) == years


def test_to_years_unknown_unit_is_none():
    assert to_years(3, "fortnights") is None


def test_trial_ages_use_the_same_conversion():
    assert age_to_years("6 Months", 0) == to_years(6, "months")
    assert age_to_years(None, 999) == 999        # no maximum age: default stays


# --- PatientKeywords.age_years ------------------------------------------------

def make_keywords(**fields):
    return PatientKeywords(summary="s", keywords=["k"], **fields)


def test_patient_age_in_months_converted_to_years():
    assert make_keywords(age=3, age_unit="months").age_years == 0.25


def test_patient_age_without_unit_assumed_years():
    assert make_keywords(age=58).age_years == 58


def test_patient_age_unknown_is_none():
    kw = make_keywords()
    assert kw.age_years is None and kw.sex is None
