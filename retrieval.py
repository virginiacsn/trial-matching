"""Trial retrieval (Track A, step 2): BM25 and MedCPT per keyword, fused with weighted RRF."""

import hashlib
import json
from collections import defaultdict
from typing import Protocol

import numpy as np
import torch
from nltk.tokenize import word_tokenize
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoTokenizer

from config import EMBEDDING_CACHE_DIR, RRF_C, RETRIEVE_N, TOP_K
from data_loader import Trial


# --- Retriever interface -----------------------------------------------------

class Retriever(Protocol):
    """Anything with a search method: returns trial ids for a query, best first."""

    def search(self, query: str, n: int) -> list[str]:
        ...


# --- BM25 (lexical search) ---------------------------------------------------

class BM25Retriever:
    """Lexical search: BM25 over each trial's title, diseases and inclusion criteria."""

    def __init__(self, trials: dict[str, Trial]):
        trials_tokenized = []
        for tr in trials.values():
            text = " ".join([tr.title, *tr.diseases, tr.inclusion])
            tokenized = word_tokenize(text.lower())
            trials_tokenized.append(tokenized)
        self.ids = list(trials)
        self.bm25 = BM25Okapi(trials_tokenized)

    def search(self, query: str, n: int) -> list[str]:
        tokenized = word_tokenize(query.lower())
        scores = self.bm25.get_scores(tokenized)
        top_n = np.argsort(scores)[::-1][:n]  # highest scores first
        top_ids = [self.ids[i] for i in top_n]
        return top_ids


# --- MedCPT (dense search) ---------------------------------------------------

def get_medcpt_input(tr: Trial) -> list[str]:
    """The [title, body] pair the MedCPT article encoder expects."""
    return [tr.title, f"{tr.summary} {tr.inclusion}"]


def encode_trials(trials: dict[str, Trial], batch_size: int = 32) -> np.ndarray:
    """Embed every trial with the MedCPT article encoder, in batches. Shape (n_trials, 768)."""
    tokenizer = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder")
    model = AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder")

    medcpt_input = [get_medcpt_input(tr) for tr in trials.values()]

    chunks = []
    with torch.no_grad():
        for start in range(0, len(medcpt_input), batch_size):
            batch = medcpt_input[start : start + batch_size]
            encoded = tokenizer(
                batch,
                truncation=True,
                padding=True,
                return_tensors="pt",
                max_length=512,
            )
            embeds = model(**encoded).last_hidden_state[
                :, 0, :
            ]  # [CLS] token = whole-text embedding
            chunks.append(embeds.numpy())
            print(f"encoded {start + len(batch)}/{len(medcpt_input)}")

    return np.vstack(chunks)


def load_or_encode_trials(trials: dict[str, Trial]) -> np.ndarray:
    """Load cached trial embeddings, or encode and cache them on the first run."""
    # Hash the encoder inputs, so editing get_medcpt_input or the trial set gives a new cache file
    sha_input = [[tid, *get_medcpt_input(tr)] for tid, tr in trials.items()]
    sha = hashlib.sha256(json.dumps(sha_input).encode()).hexdigest()[:12]
    path = EMBEDDING_CACHE_DIR / f"medcpt_{sha}.npz"

    if path.exists():
        with np.load(path) as data:
            return data["embeddings"]

    embeddings = encode_trials(trials)
    EMBEDDING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=list(trials), embeddings=embeddings)
    return embeddings


class MedCPTRetriever:
    """Semantic search: dot product between MedCPT query and trial embeddings."""

    def __init__(self, trials: dict[str, Trial]):
        self.ids = list(trials)
        self.embeddings = load_or_encode_trials(trials)

        self.query_tokenizer = AutoTokenizer.from_pretrained(
            "ncbi/MedCPT-Query-Encoder"
        )
        self.query_model = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder")

    def search(self, query: str, n: int) -> list[str]:
        with torch.no_grad():
            encoded = self.query_tokenizer(
                query, truncation=True, return_tensors="pt", max_length=64
            )
            query_embed = self.query_model(**encoded).last_hidden_state[:, 0, :]

        scores = self.embeddings @ query_embed.numpy()[0]
        top_n = np.argsort(scores)[::-1][:n]  # highest scores first
        top_ids = [self.ids[i] for i in top_n]
        return top_ids


# --- Fusion and entry point --------------------------------------------------

def fuse(
    ranked_lists: dict[str, list[list[str]]],
    c: int = RRF_C,
    keyword_weight=lambda i: 1 / (i + 1),
) -> list[tuple[str, float]]:
    """Weighted reciprocal rank fusion over all retrievers and keywords, best trial first."""
    score = defaultdict(float)
    for retriever_list in ranked_lists.values():
        for keyword_idx, ranked_ids in enumerate(retriever_list):
            for rank, trial in enumerate(ranked_ids):
                score[trial] += (1 / (rank + c)) * keyword_weight(keyword_idx)

    return sorted(score.items(), key=lambda pair: pair[1], reverse=True)


def retrieve(
    keywords: list[str], retrievers: list[Retriever], n: int = RETRIEVE_N, k: int = TOP_K, c: int = RRF_C
) -> list[tuple[str, float]]:
    """Search every keyword with every retriever, fuse the rankings, and keep the top k."""
    ranked_lists = {}
    for ret in retrievers:
        name = type(ret).__name__
        ranked_lists[name] = [ret.search(kw, n) for kw in keywords]

    return fuse(ranked_lists, c)[:k]
