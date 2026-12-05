"""Keyword extraction from patient notes (Track A, step 1), with a per-model cache for the SIGIR evals."""

import hashlib
import json
from pathlib import Path

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field, field_validator

from config import KEYWORD_CACHE_DIR, KEYWORD_MODEL
from prompts import get_patient_prompt


# --- Data model --------------------------------------------------------------

class PatientKeywords(BaseModel):
    """A patient summary plus ranked search keywords, as returned by the model."""
    summary: str = Field(description="Summary of medical status of the patient, 2-3 sentences.")
    keywords: list[str] = Field(description="List of unique keywords. Maximum 20. Order from most to least relevant.")

    @field_validator("keywords")
    @classmethod
    def clean(cls, kws: list[str]) -> list[str]:
        """Clean the keywords whenever a PatientKeywords is created (model output or cache)."""
        return clean_keywords(kws)


def clean_keywords(kws: list[str], max_n: int = 20) -> list[str]:
    """Strip, lowercase, drop empty and duplicate keywords (keeping order), and keep the first max_n."""
    kws_unique = list(dict.fromkeys(k.strip().lower() for k in kws if k.strip()))
    return kws_unique[:max_n]


# --- LLM extraction ----------------------------------------------------------

def extract_keywords(note: str, model: str = KEYWORD_MODEL) -> PatientKeywords:
    """Call the model once for one patient note. Not cached, so the app can use it too."""
    llm = init_chat_model(f"anthropic:{model}")
    extractor = llm.with_structured_output(PatientKeywords)
    response = extractor.invoke(get_patient_prompt(note))
    return response


# --- Cache -------------------------------------------------------------------

def _load_cache(path: Path) -> dict:
    """Return the cached results, or an empty dict if there is no cache file yet."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_cache(path: Path, data: dict) -> None:
    """Write the results to the cache file, creating its folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_cached_keywords(patients: dict[str, str], model: str = KEYWORD_MODEL) -> dict[str, PatientKeywords]:
    """Keywords for each patient, calling the model only for patients not cached yet."""
    path = KEYWORD_CACHE_DIR / f"{model}.json"
    prompt_sha = hashlib.sha256(get_patient_prompt("").encode()).hexdigest()[:12]

    cache = _load_cache(path)

    for pid, note in patients.items():
        entry = cache.get(pid)
        if entry is not None and entry["prompt_sha"] == prompt_sha:
            continue  # cache hit
        result = extract_keywords(note, model)
        cache[pid] = {"prompt_sha": prompt_sha, **result.model_dump()}
        _save_cache(path, cache)  # save after each new result, so a crash loses nothing

    return {pid: PatientKeywords(**cache[pid]) for pid in patients}
