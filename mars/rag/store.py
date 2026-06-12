"""ChromaDB-backed evidence store with a local embedding model.

Embeddings are computed locally via `sentence-transformers/all-MiniLM-L6-v2`
(through Chroma's `SentenceTransformerEmbeddingFunction`) - no embedding API
or network call is made to score a chunk.

Evidence chunks are stored with stable IDs of the form
`{ticker}:{source}:{as_of}:{chunk_n}`, so a finding's evidence can be traced
back to the run that produced it and the specific chunk it came from.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from mars.agents.base import BaseAgent
from mars.config.settings import get_env

DEFAULT_CHROMA_PATH = Path(get_env("CHROMA_DB_PATH", "data/chroma"))
COLLECTION_NAME = "evidence"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split `text` into overlapping fixed-size chunks, dropping empty ones."""
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


class EvidenceStore:
    def __init__(self, path: str | Path = DEFAULT_CHROMA_PATH) -> None:
        self._client = chromadb.PersistentClient(path=str(path))
        self._embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME, embedding_function=self._embedding_fn
        )

    def ingest(self, ticker: str, source: str, as_of: str, text: str) -> list[str]:
        """Chunk `text` and upsert it under stable `{ticker}:{source}:{as_of}:{n}` IDs."""
        chunks = chunk_text(text)
        if not chunks:
            return []

        ids = [f"{ticker}:{source}:{as_of}:{i}" for i in range(len(chunks))]
        metadatas = [
            {"ticker": ticker, "source": source, "date": as_of, "chunk_n": i} for i in range(len(chunks))
        ]
        self._collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
        return ids

    def query(self, query_text: str, ticker: str | None = None, top_k: int = 5) -> list[dict]:
        """Return the top-k chunks most similar to `query_text`."""
        where = {"ticker": ticker} if ticker else None
        result = self._collection.query(query_texts=[query_text], n_results=top_k, where=where)

        return [
            {
                "id": result["ids"][0][i],
                "document": result["documents"][0][i],
                "metadata": result["metadatas"][0][i],
                "distance": result["distances"][0][i],
            }
            for i in range(len(result["ids"][0]))
        ]


async def ingest_run_evidence(
    agents: list[BaseAgent], ticker: str, store: EvidenceStore, as_of: str | None = None
) -> dict[str, list[str]]:
    """Ingest the evidence each agent used for `ticker` into `store`.

    Re-fetches via each agent's (cache-first) `fetch` and chunks the same
    text rendered by `build_context` - the text the model actually saw.
    Agents with no usable evidence (fetch returns falsy) are skipped. This
    is a separate, additive step: it does not call `analyze` and does not
    change the signals agents produce.
    """
    as_of = as_of or date.today().isoformat()

    ingested: dict[str, list[str]] = {}
    for agent in agents:
        data = await agent.fetch(ticker)
        if not data:
            continue
        text = agent.build_context(ticker, data)
        ingested[agent.agent_id] = store.ingest(ticker, agent.agent_id, as_of, text)

    return ingested
