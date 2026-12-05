"""Local dev VectorStore backend: Chroma (on-disk) + sentence-transformers embeddings.
No API key or cloud dependency ,  this is what runs before a Databricks workspace exists.
"""

from __future__ import annotations

import chromadb

from policypilot.config import CHROMA_DIR, EMBEDDING_MODEL
from policypilot.retrieval.base import SearchResult

_COLLECTION_NAME = "policypilot_filings"


class LocalChromaVectorStore:
    def __init__(self, persist_dir: str | None = None, *, embedder=None):
        persist_dir = persist_dir or str(CHROMA_DIR)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(_COLLECTION_NAME)
        if embedder is None:
            from sentence_transformers import SentenceTransformer

            embedder = SentenceTransformer(EMBEDDING_MODEL)
        self._embedder = embedder

    def upsert(self, ids: list[str], texts: list[str], metadatas: list[dict]) -> None:
        if len(ids) != len(texts) or len(ids) != len(metadatas):
            raise ValueError("IDs, texts and metadata must have equal lengths")
        if len(set(ids)) != len(ids):
            raise ValueError("IDs must be unique within an upsert")
        if not ids:
            return
        # Bound both model memory and provider request size for long filings.
        # Each batch is independent; a later failure can leave earlier batches written.
        batch_size = min(256, self._client.get_max_batch_size())
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            embeddings = self._embedder.encode(texts[start:end], show_progress_bar=False).tolist()
            self._collection.upsert(
                ids=ids[start:end],
                documents=texts[start:end],
                metadatas=metadatas[start:end],
                embeddings=embeddings,
            )

    def search(self, query: str, k: int = 5, ticker: str | None = None) -> list[SearchResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be nonempty text")
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        count = self.count()
        if not count:
            return []
        query_embedding = self._embedder.encode([query], show_progress_bar=False).tolist()
        query_kwargs = {"query_embeddings": query_embedding, "n_results": min(k, count)}
        if ticker:
            query_kwargs["where"] = {"ticker": ticker}
        results = self._collection.query(**query_kwargs)
        out: list[SearchResult] = []
        docs = results.get("documents") or [[]]
        metas = results.get("metadatas") or [[]]
        dists = results.get("distances") or [[]]
        for text, meta, dist in zip(docs[0], metas[0], dists[0], strict=False):
            out.append(SearchResult(text=text, score=1 - dist, metadata=meta))
        return out

    def count(self) -> int:
        return self._collection.count()
