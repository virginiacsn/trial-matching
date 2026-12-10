# trial-matching

An LLM-powered assistant that matches patients to clinical trials. Given a free-text patient description, it retrieves relevant trials from a collection of 3,621 and assesses the patient against each trial's inclusion and exclusion criteria.

The system pairs a LangGraph agent with a hybrid retrieval and criterion-level matching pipeline, based on the [TrialGPT](https://doi.org/10.1038/s41467-024-53081-z) architecture [1] and evaluated on the SIGIR 2016 patient–trial benchmark [4].

> Research prototype, not intended for clinical use. It runs on a fixed benchmark collection; real-world use would require a database of current trials.

## Technical highlights

| Area                      | Implementation                                                                      | Technologies                                     |
| ------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------ |
| **Agent orchestration**   | Tool-calling agent for trial search and lookup, with multi-turn conversation        | LangGraph, LangChain, Claude, Gradio             |
| **Information retrieval** | Hybrid lexical and dense retrieval with weighted rank fusion                        | BM25, MedCPT, PyTorch, Hugging Face Transformers |
| **Structured LLM output** | Schema-validated extraction and criterion labels, with automatic retry and fallback | Pydantic                                         |
| **Evaluation**            | Retrieval and ranking metrics (Recall@K, nDCG, MRR), ablations, held-out test split | NumPy, SIGIR 2016 benchmark                      |
| **Safety**                | Guardrail suite covering prompt injection, medical advice and hallucinated trials   | Rule-based checks, LLM-as-judge                  |
| **Engineering**           | Concurrent inference, response caching, token and cost tracking, unit tests         | pytest, uv                                       |

## Architecture

```
patient description
   │
   ├─ 1. Extraction   LLM generates ranked search keywords, age and sex
   ├─ 2. Retrieval    BM25 + MedCPT per keyword, combined with rank fusion
   ├─ 3. Filtering    trials outside the patient's age and sex are removed
   ├─ 4. Matching     LLM labels each criterion: true / false / unknown / not applicable
   └─ 5. Ranking      deterministic score computed from the labels
   │
ranked trials with criterion-level assessment
```

The agent exposes the pipeline as a tool, alongside a second tool that retrieves current trial status, sites and study design from the ClinicalTrials.gov API.

## Design decisions

| Decision                            | Rationale                                                                                            | Reference |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------- | --------- |
| Keyword-based queries               | Clinical notes often describe symptoms without naming the condition, which limits direct retrieval   | [1]       |
| Hybrid retrieval                    | BM25 captures exact terminology; MedCPT, trained on PubMed search logs, captures semantic similarity | [1, 2]    |
| Weighted reciprocal rank fusion     | Combines rankings without score calibration and prioritizes the primary condition                    | [1, 3]    |
| Criterion-level matching            | Produces interpretable decisions, with a rationale for each label                                    | [1]       |
| Explicit "unknown" label            | Separates missing information from failed criteria                                                   | [1]       |
| Deterministic scoring and rendering | Keeps ranking logic and output format reproducible, independent of the LLM                           | –         |

## Evaluation

Each component is evaluated separately:

- **Retrieval:** Recall@K across query types, retrievers and fusion settings.
- **Ranking:** nDCG@10, P@10 and MRR against expert relevance labels, compared with a retrieval-only baseline.
- **Assistant behavior:** guardrail cases assessed with rule-based checks and an LLM judge.

Patients are divided into development and held-out test sets, stratified by year.

```bash
uv run python -m evals.run_retrieval
uv run python -m evals.run_ranking
uv run python -m evals.run_evals guardrail
```

## Getting started

**Requirements:** Python 3.12.2, [uv](https://docs.astral.sh/uv/) and an Anthropic API key, set as `ANTHROPIC_API_KEY` in a `.env` file.

```bash
uv sync
uv run python -m nltk.downloader punkt_tab
uv run python app.py
```

Trial embeddings are computed and cached on the first search. Sample queries are available in [`example_queries.md`](example_queries.md).

To run the unit tests, which make no API calls:

```bash
uv run pytest
```

## Project structure

| Module                              | Description                                |
| ----------------------------------- | ------------------------------------------ |
| `app.py`, `main.py`, `tools.py`     | Chat interface, agent graph and tools      |
| `keywords.py`                       | Patient keyword and demographic extraction |
| `retrieval.py`                      | BM25 and MedCPT retrieval, rank fusion     |
| `eligibility.py`                    | Criterion matching, scoring and ranking    |
| `prompts.py`                        | Prompt templates                           |
| `data_loader.py`, `demographics.py` | Dataset loading and demographic filtering  |
| `evals/`, `tests/`                  | Evaluation suites and unit tests           |

## Limitations

- Criterion labels are LLM-generated and require confirmation by the trial team.
- The benchmark contains trials registered before about 2016, most of which are no longer recruiting. Matching patients to open trials would require replacing it with a current collection, such as one built from the ClinicalTrials.gov API and refreshed regularly.

## Data and attribution

- **Benchmark:** patient descriptions, trials and relevance labels in `data/sigir/` come from the SIGIR 2016 collection by Koopman and Zuccon [4] ([CSIRO dataset](https://data.csiro.au/collection/csiro:17152), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), as preprocessed by the TrialGPT authors [1]. This repository adds trial age and sex limits, and cached keywords and criterion labels generated from the collection. These additions are shared under the same license.
- **Trial records:** the source is [ClinicalTrials.gov](https://clinicaltrials.gov). The trial text is a historical snapshot and may differ from the current records.
- **Prompts:** keyword extraction and criterion matching prompts are adapted from [TrialGPT](https://github.com/ncbi-nlp/TrialGPT) [1].

## References

1. Jin et al. (2024). [Matching patients to clinical trials with large language models](https://doi.org/10.1038/s41467-024-53081-z) (TrialGPT). _Nature Communications_ 15, 9074. [Code and preprocessed data](https://github.com/ncbi-nlp/TrialGPT).
2. Jin et al. (2023). [MedCPT: Contrastive pre-trained transformers with large-scale PubMed search logs for zero-shot biomedical information retrieval](https://doi.org/10.1093/bioinformatics/btad651). _Bioinformatics_ 39.
3. Cormack, Clarke and Büttcher (2009). [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114). _SIGIR '09_.
4. Koopman and Zuccon (2016). [A test collection for matching patients to clinical trials](https://doi.org/10.1145/2911451.2914672). _SIGIR '16_.
