import pytest

from data_loader import load_qrels, load_trials, patient_split


# --- Trial field cleaning (on real corpus trials) ----------------------------

@pytest.fixture(scope="module")   # load the corpus once for all tests in this file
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
    assert trial.enrollment == 10      # raw value is the string '10.0'


# --- Dev/test split ----------------------------------------------------------

def test_split_is_disjoint_complete_and_reproducible():
    dev, test = patient_split()
    assert not set(dev) & set(test)
    assert len(dev) + len(test) == len(load_qrels())
    assert (dev, test) == patient_split()
