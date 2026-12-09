from keywords import clean_keywords


def test_strips_and_lowercases():
    assert clean_keywords(["  Chest Pain "]) == ["chest pain"]


def test_removes_duplicates_keeping_first_position():
    assert clean_keywords(["copd", "asthma", "COPD"]) == ["copd", "asthma"]


def test_drops_empty_and_whitespace_only():
    assert clean_keywords(["copd", "", "   ", "\n"]) == ["copd"]


def test_truncates_to_max_n():
    kws = [f"k{i}" for i in range(30)]
    assert clean_keywords(kws) == kws[:20]
