"""Search over the ATT&CK knowledge base, plus the raw-log index used only by the baseline.

Three interchangeable methods, compared in evaluation/eval_retrieval.py:
  bm25    keyword search
  dense   cosine similarity of nomic-embed-text embeddings (local, through Ollama)
  hybrid  both rankings merged with reciprocal rank fusion
"""
import hashlib
import json
import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from app.config import DATA, EMBED_MODEL, KB_FILE, LOG_FILE, OLLAMA_URL


def tokenize(text):
    return re.findall(r"[a-z0-9.]*[a-z0-9]", text.lower())


@lru_cache
def embedder():
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)


def embed_documents(texts):
    """Embeds texts once and keeps the vectors in data/, keyed by model and content."""
    key = hashlib.sha1((EMBED_MODEL + "\0".join(texts)).encode()).hexdigest()[:12]
    cache = DATA / f"embeddings_{key}.npy"
    if cache.exists():
        return np.load(cache)
    # nomic-embed-text expects these task prefixes on documents and queries.
    parts = [embedder().embed_documents(["search_document: " + t for t in texts[i:i + 32]])
             for i in range(0, len(texts), 32)]
    vectors = np.array([v for part in parts for v in part], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    np.save(cache, vectors)
    return vectors


class Index:
    def __init__(self, texts):
        self.texts = texts
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def rank(self, query, method="hybrid"):
        """Document positions, best first."""
        orders = []
        if method in ("bm25", "hybrid"):
            orders.append(np.argsort(-self.bm25.get_scores(tokenize(query)), kind="stable"))
        if method in ("dense", "hybrid"):
            q = np.array(embedder().embed_query("search_query: " + query), dtype=np.float32)
            orders.append(np.argsort(-(embed_documents(self.texts) @ q), kind="stable"))
        if len(orders) == 1:
            return orders[0].tolist()
        score = np.zeros(len(self.texts))
        for order in orders:
            score[order] += 1.0 / (60 + np.arange(len(order)))
        return np.argsort(-score, kind="stable").tolist()


@lru_cache
def load_kb():
    return json.loads(KB_FILE.read_text(encoding="utf-8"))["techniques"]


@lru_cache
def kb_index():
    return Index([f"{d['id']} {d['name']}. {d['description']}" for d in load_kb()])


def search_kb(query, k=3, method="hybrid"):
    kb = load_kb()
    order = kb_index().rank(query, method)
    # A technique ID in the query, or a query that is exactly a technique name, is a direct reference, so it goes first.
    ids = [t.upper() for t in re.findall(r"\bt\d{4}(?:\.\d{3})?\b", query.lower())]
    exact = [i for i, d in enumerate(kb) if d["id"] in ids or d["name"].split(": ")[-1].lower() == query.strip().lower()]
    order = exact + [i for i in order if i not in exact]
    return [kb[i] for i in order[:k]]


@lru_cache
def log_chunks(lines_per_chunk=15):
    lines = LOG_FILE.read_text(encoding="utf-8").splitlines()
    return ["\n".join(lines[i:i + lines_per_chunk]) for i in range(0, len(lines), lines_per_chunk)]


@lru_cache
def log_index():
    return Index(log_chunks())


def search_raw_logs(query, k=4, method="hybrid"):
    """Baseline only: retrieve pieces of the raw log file as plain text, in time order."""
    return [log_chunks()[i] for i in sorted(log_index().rank(query, method)[:k])]
