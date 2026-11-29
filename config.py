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
DEMOGRAPHICS_PATH = SIGIR_DIR / "trial_demographics.jsonl"

load_dotenv(BASE_DIR / ".env")

# API gateway (OpenAI-compatible)
GATEWAY_URL = "https://k7uffyg03f.execute-api.us-east-1.amazonaws.com/prod/openai/v1"
API_GATEWAY_KEY = os.getenv("API_GATEWAY_KEY")

# Logging (utils/logger.py)
LOG_DIR = os.getenv("LOG_DIR", str(BASE_DIR / "logs"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Models
MODEL = "openai:gpt-4o-mini"           # assistant
JUDGE_MODEL = MODEL                    # eval judges use the same model as the assistant
MAX_CONTEXT_TOKENS = 60000             # conversation history kept before trimming

# ClinicalTrials.gov
CTGOV_API_URL = "https://clinicaltrials.gov/api/v2/studies"

# Retrieval and tools
DEFAULT_N_RESULTS = 3                  # trials returned when the user doesn't ask for a number
MAX_LOCATIONS = 10                     # US sites listed per trial by get_clinical_trial
