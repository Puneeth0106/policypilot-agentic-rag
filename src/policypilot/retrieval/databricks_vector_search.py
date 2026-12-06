"""Production VectorStore backend: Databricks Vector Search over a Delta-synced UC table.

Uses self-managed embeddings (the `embedding` column in policypilot_dev.filings.chunks,
computed with the same sentence-transformers model as local dev) so switching from
LocalChromaVectorStore never changes embedding dimensionality or retrieval semantics ,
only where the vectors live. Provisioning is a one-time click-through in the workspace UI
(create the endpoint + Delta-Sync index over policypilot_dev.filings.chunks with
`embedding` as the embedding vector column) ,  see README "Next steps".

New chunks are written directly to the Delta table (see notebooks/seed_chunks_table.py);
the Delta-Sync index picks them up automatically via Change Data Feed, so `upsert` here
is intentionally not the ingestion path ,  it exists only to satisfy the VectorStore
protocol for any code that calls it generically.
"""

from __future__ import annotations

import math
import os

from policypilot.config import EMBEDDING_MODEL
from policypilot.retrieval.base import SearchResult

RESULT_COLUMNS = ["chunk_id", "text", "ticker", "company", "filing_date", "accession_number"]


class DatabricksVectorSearchStore:
    def __init__(self, *, endpoint_name: str, index_name: str):
        from databricks.vector_search.client import VectorSearchClient
        from sentence_transformers import SentenceTransformer

        # VectorSearchClient's auto-detection relies on MLflow's notebook-context
        # resolver, which doesn't apply inside a Databricks App process. Databricks
        # Apps inject DATABRICKS_HOST/CLIENT_ID/CLIENT_SECRET for the app's own
        # service principal ,  pass those explicitly instead. DATABRICKS_HOST is
        # injected as a bare hostname (no scheme), which the client requires.
        host = os.environ.get("DATABRICKS_HOST")
        if host and not host.startswith("http"):
            host = f"https://{host}"
        self._client = VectorSearchClient(
            workspace_url=host,
            service_principal_client_id=os.environ.get("DATABRICKS_CLIENT_ID"),
            service_principal_client_secret=os.environ.get("DATABRICKS_CLIENT_SECRET"),
        )
        self._index = self._client.get_index(endpoint_name=endpoint_name, index_name=index_name)
        self._embedder = SentenceTransformer(EMBEDDING_MODEL)

    def upsert(self, ids: list[str], texts: list[str], metadatas: list[dict]) -> None:
        raise NotImplementedError(
            "Write new chunks to policypilot_dev.filings.chunks directly (see "
            "notebooks/seed_chunks_table.py) ,  the Delta-Sync index picks up changes "
            "automatically via Change Data Feed."
        )

    def search(self, query: str, k: int = 5, ticker: str | None = None) -> list[SearchResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        query_vector = self._embedder.encode([query], show_progress_bar=False)[0].tolist()
        search_kwargs = {"query_vector": query_vector, "columns": RESULT_COLUMNS, "num_results": k}
        if ticker:
            search_kwargs["filters"] = {"ticker": ticker}
        raw = self._index.similarity_search(**search_kwargs)
        return _parse_response(raw)


def _parse_response(raw: dict) -> list[SearchResult]:
    """Bind values to the provider's manifest, never a guessed column order.

    Reject incomplete responses and malformed rows as a whole. Treating them as
    an empty corpus or returning a partial list would hide a backend failure.
    Do not include raw provider data in validation errors.
    """
    try:
        names = [column["name"] for column in raw["manifest"]["columns"]]
        required = {*RESULT_COLUMNS, "score"}
        if len(names) != len(set(names)) or not required.issubset(names):
            raise ValueError
        rows = raw["result"]["data_array"]
        if not isinstance(rows, list):
            raise ValueError
        results = []
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) != len(names):
                raise ValueError
            record = dict(zip(names, row, strict=True))
            if any(
                not isinstance(record[name], str) or not record[name].strip()
                for name in RESULT_COLUMNS
            ):
                raise ValueError
            if isinstance(record["score"], bool):
                raise ValueError
            score = float(record["score"])
            if not math.isfinite(score):
                raise ValueError
            results.append(
                SearchResult(
                    text=record["text"],
                    score=score,
                    metadata={name: record[name] for name in RESULT_COLUMNS[2:]},
                )
            )
        return results
    except (KeyError, TypeError, ValueError, OverflowError):
        raise ValueError("Invalid Vector Search response") from None
