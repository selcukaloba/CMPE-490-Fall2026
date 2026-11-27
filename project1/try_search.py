"""Try a search on the saved index and see which passages come back, in order.

    uv run python try_search.py "last day to drop a course without a W"

A helper for testing retrieval only; the assistant doesn't use it.
"""

import sys

from langchain_core.vectorstores import InMemoryVectorStore

import config
from embeddings import make_embeddings

K = 8

query = " ".join(sys.argv[1:]) or "last day to drop a course without a W"
store = InMemoryVectorStore.load(str(config.VECTOR_STORE_FILE), make_embeddings())

print(f"query: {query!r}  (prefixes {'on' if config.EMBED_PREFIXES else 'off'})")
for rank, (doc, score) in enumerate(store.similarity_search_with_score(query, k=K), start=1):
    first_line = doc.page_content.splitlines()[1][:60]
    print(f"{rank}. {score:.3f}  {doc.metadata['document']} p.{doc.metadata['page']}: {first_line}")