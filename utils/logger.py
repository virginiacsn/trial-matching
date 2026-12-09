"""Logging for the whole project: one file per day in LOG_DIR, plus the console.

Call setup_logging() once at an entry point (app, eval runner). After that, any module's
logging.getLogger(__name__) writes to logs/YYYY-MM-DD.log, with no logger passed around.
"""

import logging
import os
import sys
from datetime import date

from config import BASE_DIR, LOG_DIR, LOG_LEVEL

FILE_FORMAT = "%(asctime)s %(levelname)s %(name)s:%(lineno)d %(message)s"
CONSOLE_FORMAT = "%(asctime)s %(levelname)s %(message)s"
# Libraries that log every HTTP request at INFO
NOISY_LOGGERS = ("httpx", "httpx2", "httpcore", "urllib3", "anthropic", "openai")
# huggingface_hub warns on every model load without an HF_TOKEN (models load from the local
# cache anyway). It resets its own logger level when imported, from HF_HUB_VERBOSITY.
HF_HUB_VERBOSITY = "error"

_configured = False


def setup_logging(log_dir=LOG_DIR, level=LOG_LEVEL) -> None:
    """Send all logging to logs/<today>.log (appended) and the console, and log the command.

    Safe to call more than once: only the first call configures anything. Uncaught
    exceptions are logged too, so a run that crashes still leaves a trace in the file.
    """
    global _configured
    if _configured:
        return
    _configured = True

    log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_dir / f"{date.today():%Y-%m-%d}.log")
    file_handler.setFormatter(logging.Formatter(FILE_FORMAT))
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(CONSOLE_FORMAT))

    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(file_handler)
    root.addHandler(console_handler)
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    os.environ.setdefault("HF_HUB_VERBOSITY", HF_HUB_VERBOSITY)
    logging.getLogger("huggingface_hub").setLevel(HF_HUB_VERBOSITY.upper())  # if already imported

    sys.excepthook = _log_uncaught
    logging.getLogger(__name__).info("Run: %s", get_command())


def get_command() -> str:
    """The command line of this run, with the script path relative to the repo when possible."""
    script = str(sys.argv[0])
    if script.startswith(str(BASE_DIR)):
        script = script[len(str(BASE_DIR)) + 1:]
    return " ".join(["python", script, *sys.argv[1:]])


def _log_uncaught(exc_type, exc, tb) -> None:
    if not issubclass(exc_type, KeyboardInterrupt):
        logging.getLogger(__name__).critical("Uncaught exception", exc_info=(exc_type, exc, tb))
    sys.__excepthook__(exc_type, exc, tb)


def get_logger(name: str) -> logging.Logger:
    """A named logger, with logging set up if it isn't yet (used by main.py and app.py)."""
    setup_logging()
    return logging.getLogger(name)
