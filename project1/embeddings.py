"""The embedding model, shared by index.py and mcp_server.py.

Both scripts must embed with the same model and the same settings, so they
both get it from make_embeddings() here.

nomic-embed-text was trained with a task prefix in front of every text:
"search_document: " for the passages that are stored, and "search_query: "
for the question that is searched. Without them it still works, but it
matches questions to passages less well. config.EMBED_PREFIXES turns them on.
"""

from langchain_ollama import OllamaEmbeddings

import config


class PrefixedOllamaEmbeddings(OllamaEmbeddings):
    """OllamaEmbeddings that adds nomic's task prefixes before embedding."""

    def embed_documents(self, texts):
        return super().embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text):
        return super().embed_query(f"search_query: {text}")

    async def aembed_documents(self, texts):
        return await super().aembed_documents([f"search_document: {t}" for t in texts])

    async def aembed_query(self, text):
        return await super().aembed_query(f"search_query: {text}")


def make_embeddings():
    """Return the embedding model that index.py and mcp_server.py both use."""
    if config.EMBED_PREFIXES:
        return PrefixedOllamaEmbeddings(model=config.EMBED_MODEL)
    return OllamaEmbeddings(model=config.EMBED_MODEL)