"""Project settings: paths, models, API endpoints and retrieval constants.

Secrets stay in .env; this module loads it and exposes the values the code needs.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

SIGIR_DIR = DATA_DIR / "sigir"
CORPUS_PATH = SIGIR_DIR / "corpus.jsonl"
QUERIES_PATH = SIGIR_DIR / "queries.jsonl"
QRELS_PATH = SIGIR_DIR / "qrels" / "test.tsv"
DEMOGRAPHICS_PATH = SIGIR_DIR / "trial_demographics.jsonl"

KEYWORD_CACHE_DIR = SIGIR_DIR / "cache" / "keywords"
EMBEDDING_CACHE_DIR = SIGIR_DIR / "cache" / "embeddings"
CRITERIA_CACHE_DIR = SIGIR_DIR / "cache" / "criteria"

load_dotenv(BASE_DIR / ".env")

# API gateway (OpenAI-compatible)
GATEWAY_URL = "https://k7uffyg03f.execute-api.us-east-1.amazonaws.com/prod/openai/v1"
API_GATEWAY_KEY = os.getenv("API_GATEWAY_KEY")

# Anthropic API key
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# Logging (utils/logger.py)
LOG_DIR = BASE_DIR / "logs"
LOG_LEVEL = "INFO"

# Models
MODEL = "claude-haiku-5-5"           # assistant
JUDGE_MODEL = MODEL                    # eval judges use the same model as the assistant
MAX_CONTEXT_TOKENS = 60000             # conversation history kept before trimming
KEYWORD_MODEL = "claude-haiku-5-5"
CRITERIA_MODEL = "claude-haiku-5-5"

# USD per million tokens (input, output), for the cost of each call in the logs.
# A model with no price here is logged with "cost unknown".
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
LLM_LOG_EVERY = 50         # log a usage line (calls, cost so far) every this many LLM calls
LLM_WARN_COST_USD = 0.05   # warn about any single call costing more (a Haiku criteria call is ~$0.0005)

_usage_tracker = None


def get_usage_tracker():
    """The one LLMUsageTracker shared by every model from get_llm (created on first use)."""
    global _usage_tracker
    if _usage_tracker is None:
        from utils.usage import LLMUsageTracker  # imported here so config stays light
        _usage_tracker = LLMUsageTracker(PRICES, LLM_LOG_EVERY, LLM_WARN_COST_USD)
    return _usage_tracker


def get_llm(model_id: str):
    """Return a LangChain chat model from an id like "claude-haiku-5-5" or "openai:gpt-4o-mini".

    The prefix names the provider; with no prefix the model is assumed to be Anthropic's.
    Only hosted API providers are supported (no local models, see docs/eval-plan.md).
    """
    from langchain.chat_models import init_chat_model  # imported here so config stays light

    provider, _, name = model_id.rpartition(":")
    provider = provider or "anthropic"
    callbacks = [get_usage_tracker()]  # every call is logged with its tokens and cost
    if provider == "anthropic":
        return init_chat_model(name, model_provider="anthropic", callbacks=callbacks)
    if provider == "openai":
        # The gateway authenticates with its own header, not the OpenAI api_key
        return init_chat_model(name, model_provider="openai", base_url=GATEWAY_URL,
                               api_key="any value", default_headers={"x-api-key": API_GATEWAY_KEY},
                               callbacks=callbacks)
    raise ValueError(f"Unknown provider {provider!r} in model id {model_id!r}: use 'anthropic:' or 'openai:'")


# ClinicalTrials.gov
CTGOV_API_URL = "https://clinicaltrials.gov/api/v2/studies"
CTGOV_TIMEOUT_SECONDS = 15

# Retrieval and tools
RETRIEVE_N = 1000      # trials taken from each ranked list before fusion
RRF_C = 20             # RRF constant c in 1 / (rank + c)
TOP_K = 10             # trials sent to the criterion stage (provisional, until the K sweep)

DEFAULT_N_RESULTS = 3                  # trials returned when the user doesn't ask for a number
MAX_SITES = 20                         # sites listed per trial by get_clinical_trial
