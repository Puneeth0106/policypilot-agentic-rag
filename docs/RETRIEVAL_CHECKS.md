# Local retrieval verification

## Failure and fix

The original local backend embeds and writes an entire filing in one request.
With Chroma 1.5.9, 5,462 records exceed its reported maximum of 5,461 and fail
before storing anything. The backend now uses batches of at most 256 records,
further capped by the client's reported maximum. Large inputs no longer require
one full embedding array or one oversized provider request.

Equal list lengths and unique IDs are checked before any embedding or write.
Blank queries and invalid result counts raise ValueError. Empty collections skip
query embedding. Result counts are capped to collection size. The default model
and existing collection configuration remain unchanged. An optional embedder
supports deterministic storage integration tests; production still loads the
configured sentence-transformers model when no embedder is supplied.

## Checks

`tests/test_local_store.py` uses real persistent Chroma and deterministic vectors:

- An upsert larger than the provider limit, bounded embedding calls and retrieval.
- Updates to an existing ID without duplication and ticker filtering.
- A fresh Python process reads the persisted records and updated text.
- Invalid input rejection before embedding or writes and empty-store behavior.
- Real ingestion/chunking/manifest wiring, an injected failure after the first
  stored batch, preserved prior metadata, and successful repeated retries with
  the same IDs and stable counts.

CI runs these tests on Python 3.11 and 3.12 without provider credentials or model
downloads. No in-memory replacement stands in for Chroma in these checks.

## Limits

Batch writes are not one transaction. A failed later batch leaves earlier vectors
present while the manifest retains its prior successful state. Retry with identical
input overwrites the same IDs, but does not provide rollback or isolate partial
records from searches. Concurrent writers and stale vectors after input changes
still need separate handling. Total input and chunking memory are not bounded by
this change. Backend distance scores are unchanged and are not calibrated factual
confidence. Deterministic vectors verify storage behavior, not semantic relevance.

The tests do not verify model loading, real SEC requests, Groq, Databricks, MLflow,
Streamlit interaction or deployment. Databricks writes still use its separate
Delta-table ingestion path; local batching does not apply to that backend.
