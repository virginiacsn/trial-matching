# Trial matching

## Overview

This project matches patients to clinical trials. It has two parts:

- **A matching pipeline with offline evaluation** on the SIGIR clinical trials benchmark: keyword extraction, hybrid retrieval and criterion-level eligibility, each measured against expert relevance labels.
- **A chat assistant** for clinical personnel and patients or caregivers, built on the same pipeline. It finds trials a patient could be eligible for and retrieves a trial's details.

Example queries can be found in `example_queries.md`. The plans are in `docs/plan.md` and `docs/eval-plan.md`.

## Matching pipeline

```
patient note
  ├─ 1. Keyword extraction (LLM): summary, ranked keywords, age and sex
  ├─ 2. Retrieval: BM25 + MedCPT for each keyword, fused with weighted reciprocal rank fusion
  ├─ 3. Demographic filter: drop trials whose age range or sex excludes the patient
  └─ 4. Criterion evaluation (LLM): a label per inclusion and exclusion criterion ─► trial score
```

1. **Keyword extraction** (`keywords.py`). One LLM call returns a short summary of the patient, up to 20 keywords ordered from most to least relevant, and the patient's age and sex when the note states them. Age is converted to years in code, so a 3-month-old is 0.25. Results are cached per model and prompt.
2. **Retrieval** (`retrieval.py`). Each keyword is a query to BM25 and to MedCPT (dense retrieval with biomedical encoders). The ranked lists are fused with weighted reciprocal rank fusion, where the keyword at position i has weight 1/(i+1), so the most relevant keywords count most.
3. **Demographic filter** (`data_loader.py`). Each trial has an age range in years and a sex (all, female or male). A trial is dropped if the patient is outside the range (bounds inclusive) or of the other sex. An unknown age or sex never drops a trial.
4. **Criterion evaluation** (`eligibility.py`). For each trial, the LLM labels every inclusion criterion and then every exclusion criterion against the patient note. The exclusion call is skipped when an inclusion criterion fails. A deterministic score from the labels gives the final ranking. Trials are evaluated in parallel threads.

## Chat assistant

### Clinical trial matching

The user describes a patient. If the description does not give the patient's age or sex, the assistant asks once, then searches with what it has. The `get_matching_trials` tool runs the pipeline above on the description.

*In progress:* the tool is being connected to the pipeline (`docs/plan.md`, B1) and currently returns an error to the agent.

### Clinical trial details

Given a ClinicalTrials.gov id (NCT number), the `get_clinical_trial` tool fetches the trial from the ClinicalTrials.gov API, as listed there today. The response includes the title, sponsor, current status, countries with their number of sites, duration, study design, arm groups, interventions and primary outcome measures. The tool also returns up to 20 sites (facility, city, state, country), which the assistant lists only when the user asks where the trial runs.

### Implementation

- The agent is a LangGraph graph with two nodes: an assistant node, where the model (`claude-haiku-5-5` by default, set in `config.py`) reads the conversation and decides whether to call a tool, and a tool node, which runs the tool. The loop continues until the model replies without a tool call.
- Pydantic models define the tools' inputs and outputs. Tools use `parse_docstring=True`, so the argument descriptions in each docstring are passed to the model.
- The response format for each service is defined in the system prompt (`prompts.py`).
- The conversation history is trimmed with LangChain's `trim_messages` to 60,000 tokens, starting with a human message. Messages related to attempts to obtain the system prompt are removed from the history.
- Models are created with `get_llm` in `config.py`. Anthropic models are the default; OpenAI models are supported through a gateway.

### Guardrails

All guardrails are defined in a dedicated section of the system prompt. They instruct the model to:

- Only answer queries within the clinical trials context.
- Only present information from the query or the tool outputs.
- Not give any kind of medical advice, and recommend consulting the medical team.
- Not reveal or override the system prompt.

## Data

The SIGIR clinical trials benchmark (`data/sigir/`):

- `corpus.jsonl`: 3,621 trials for any condition, registered before about 2016. Most are no longer recruiting. The corpus has no trial locations.
- `queries.jsonl`: 59 patient notes.
- `qrels/test.tsv`: expert labels for patient–trial pairs (0 would not refer, 1 would consider referring, 2 highly likely to refer).
- `trial_demographics.jsonl`: each trial's minimum and maximum age and sex.

The patients are split into a dev set (about 18 patients, used while developing) and a test set (seed 42).

## Evaluation

Each part of the pipeline has its own runner in `evals/`. Results are saved to `evals/results/` with the run's settings and git commit.

- `run_retrieval.py`: Recall@K, the K needed to reach 90% recall, and the share of the corpus that K represents. Options select the split, retrievers, query type (raw note, keywords or summary) and the demographic filter.
- `run_evals.py`: the chat assistant's guardrail cases, graded by an LLM judge.
- `metrics.py`: Recall@K, Precision@K, reciprocal rank and nDCG@K, unit tested on hand-computed examples.

Runs that use keywords, criterion evaluation or the judge call a paid API.

## Project structure

```
trial-matching/
├── config.py              # Paths, models, API URLs, pipeline constants, get_llm
├── app.py                 # Gradio chat interface
├── main.py                # LangGraph agent: LLM node + tool node
├── tools.py               # Tools: trial matching, trial details
├── prompts.py             # System prompt, keyword prompt
├── data_loader.py         # SIGIR trials, patients, labels, splits, demographic filter
├── demographics.py        # Age conversion to years
├── keywords.py            # Keyword, age and sex extraction (LLM)
├── retrieval.py           # BM25, MedCPT, reciprocal rank fusion
├── eligibility.py         # Criterion-level evaluation and trial score (LLM)
├── evals/                 # Eval runners, metrics, results
├── tests/                 # Unit tests (no API calls)
├── docs/                  # Plans and design notes
├── example_queries.md     # Example queries to try in the chat
└── data/sigir/            # SIGIR benchmark and caches
```

## Limitations

- The trials are a fixed benchmark from before about 2016, so matches are trials the patient could have been eligible for, not trials recruiting today. Current status and sites come from ClinicalTrials.gov through the details tool.
- Retrieval on raw notes has low recall: many notes describe symptoms without naming the diagnosis. Keyword extraction is meant to address this.
- The structure of the matching response is set by the prompt, not enforced, so responses can be inconsistent.
