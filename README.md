## trial-matching

A chat assistant for clinical trials that can:

- **Match a patient to trials:** you describe the patient in plain text, and it searches a collection of 3,621 trials. An LLM then checks the patient against the eligibility criteria of the best matches. The reply is a short list of trials, showing which criteria are met and which need more information.
- **Look up a trial:** you ask about a trial, and it retrieves current details such as status, sites and study design from [ClinicalTrials.gov](https://clinicaltrials.gov).

The matching approach is based on [TrialGPT](https://doi.org/10.1038/s41467-024-53081-z) [1], and it is evaluated on the SIGIR 2016 patient–trial benchmark [2].

> Research prototype, not intended for clinical use. It runs on a fixed benchmark collection; real-world use would require a database of current trials.

### Key features

| Area                      | Implementation                                                                      | Tools and methods                                |
| ------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------ |
| **LLM agent**             | Chat assistant that decides when to search for trials or look one up                | LangGraph, LangChain, Claude, Gradio             |
| **Search**                | Hybrid keyword and semantic search                                                  | BM25, MedCPT, PyTorch, Hugging Face Transformers |
| **Structured LLM output** | LLM answers are checked against a fixed format, and retried if invalid              | Pydantic                                         |
| **Evaluation**            | Search and ranking quality measured against expert labels, with a separate test set | Recall@K, nDCG, MRR                              |
| **Safety**                | Tests for prompt injection, medical advice and made-up trials                       | Automatic checks, LLM as judge                   |
| **Engineering**           | Parallel LLM calls, caching, cost tracking and unit tests                           | pytest, uv                                       |

### Design

A LangGraph agent handles the conversation and has two tools: one runs the matching pipeline below, and the other retrieves a trial's current status, sites and study design from the ClinicalTrials.gov API.

```text
patient description
   │
   ├─ 1. Keyword extraction    LLM
   ├─ 2. Hybrid retrieval      BM25 + MedCPT, reciprocal rank fusion
   ├─ 3. Age and sex filter    structured trial data
   ├─ 4. Criterion matching    LLM, parallel calls
   └─ 5. Scoring and ranking   rule-based
   │
eligible trials, with criterion-level explanations
```

1. **Keyword extraction:** an LLM converts the description into up to 20 search keywords, ordered by relevance, and extracts the patient's age and sex.
2. **Hybrid retrieval:** each keyword is searched with BM25, for exact terms, and MedCPT [3], a biomedical embedding model, for semantic similarity. Reciprocal rank fusion [4] merges the results, giving more weight to the most relevant keywords.
3. **Age and sex filter:** trials the patient is too young, too old or the wrong sex for are removed before any further LLM calls.
4. **Criterion matching:** for each of the top 10 trials, an LLM labels the inclusion and exclusion criteria as true, false, unknown or not applicable, with a reason for each.
5. **Scoring and ranking:** trials with a failed inclusion criterion or a met exclusion criterion are ruled out. The rest are ranked by the share of inclusion criteria met, with a penalty for unknowns.

### Evaluation

Each component is evaluated separately:

- **Search:** how many of the relevant trials are found (Recall@K, the share found in the top K), comparing different queries and search methods.
- **Ranking:** how well the final order agrees with expert labels (normalized discounted cumulative gain, nDCG@10; precision, P@10; and mean reciprocal rank, MRR), compared with search alone.
- **Assistant behavior:** test cases for safe and on-topic replies, graded with automatic checks and an LLM judge.

Some patients are used for development, and the rest are kept aside for a final test.

```bash
uv run python -m evals.run_retrieval --query keywords
uv run python -m evals.run_ranking
uv run python -m evals.run_evals guardrail
```

The ranking and assistant evaluations make paid API calls. The search evaluation only does so to extract keywords that are not already cached.

### Getting started

**Requirements:** Python 3.12.2, [uv](https://docs.astral.sh/uv/) and an Anthropic API key, set as `ANTHROPIC_API_KEY` in a `.env` file.

```bash
uv sync
uv run python -m nltk.downloader punkt_tab
uv run python app.py
```

The first search is slower, because the app has to process all the trials once. Sample queries are available in [`example_queries.md`](example_queries.md).

To run the unit tests, which make no API calls:

```bash
uv run pytest
```

### Project structure

| File / folder                   | Description                                              |
| ------------------------------- | -------------------------------------------------------- |
| `app.py`, `main.py`, `tools.py` | Chat interface, agent and its tools                      |
| `keywords.py`                   | Extracts keywords, age and sex from the description      |
| `retrieval.py`                  | Searches for trials with BM25 and MedCPT                 |
| `eligibility.py`                | Checks criteria, then scores and ranks trials            |
| `prompts.py`                    | Prompts                                                  |
| `config.py`                     | Paths, models and settings                               |
| `data_loader.py`                | Loads the data and filters trials by age and sex         |
| `demographics.py`               | Fetches trial age and sex limits from ClinicalTrials.gov |
| `data/sigir/`                   | Benchmark data and cached LLM outputs                    |
| `evals/`, `tests/`              | Evaluations and unit tests                               |
| `utils/`                        | Logging and cost tracking                                |

### Data

- **Benchmark:** patient descriptions, trials and relevance labels in `data/sigir/` come from the SIGIR 2016 collection by Koopman and Zuccon [2] ([CSIRO dataset](https://data.csiro.au/collection/csiro:17152), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), as preprocessed by the TrialGPT authors [1]. This repository adds trial age and sex limits, and cached keywords and criterion labels generated from the collection. These additions are shared under the same license.
- **Trial records:** the source is [ClinicalTrials.gov](https://clinicaltrials.gov). The trial text is a historical snapshot and may differ from the current records.

### Limitations

- The LLM can label criteria incorrectly, so eligibility must be confirmed with the trial team.
- The benchmark contains trials registered before about 2016, most of which are no longer recruiting. Matching patients to open trials would require replacing it with a current collection, such as one built from the ClinicalTrials.gov API and refreshed regularly.

### References

1. Jin et al. (2024). [Matching patients to clinical trials with large language models](https://doi.org/10.1038/s41467-024-53081-z) (TrialGPT). _Nature Communications_ 15, 9074. [Code and preprocessed data](https://github.com/ncbi-nlp/TrialGPT).
2. Koopman and Zuccon (2016). [A test collection for matching patients to clinical trials](https://doi.org/10.1145/2911451.2914672). _SIGIR '16_.
3. Jin et al. (2023). [MedCPT: Contrastive pre-trained transformers with large-scale PubMed search logs for zero-shot biomedical information retrieval](https://doi.org/10.1093/bioinformatics/btad651). _Bioinformatics_ 39.
4. Cormack et al. (2009). [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114). _SIGIR '09_.

### Acknowledgements

The keyword extraction and criterion matching prompts are adapted from [TrialGPT](https://github.com/ncbi-nlp/TrialGPT) [1].
