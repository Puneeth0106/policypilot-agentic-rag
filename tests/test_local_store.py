"""Real Chroma storage checks with deterministic vectors and no model downloads."""

import os
import subprocess
import sys

import numpy as np
import pytest

from policypilot.retrieval.local_chroma import LocalChromaVectorStore


class TinyEmbedder:
    def __init__(self):
        self.batch_sizes = []

    def encode(self, texts, **kwargs):
        self.batch_sizes.append(len(texts))
        return np.array([[float("supply" in text), float("recipe" in text), 1.0] for text in texts])


def make_store(path, embedder=None):
    return LocalChromaVectorStore(persist_dir=str(path), embedder=embedder or TinyEmbedder())


def test_large_upsert_respects_provider_limit_and_bounds_embedding_memory(tmp_path):
    embedder = TinyEmbedder()
    store = make_store(tmp_path, embedder)
    size = store._client.get_max_batch_size() + 1
    store.upsert([str(i) for i in range(size)], ["supply risk"] * size, [{"ticker": "AAPL"}] * size)
    assert store.count() == size
    assert max(embedder.batch_sizes) <= min(256, store._client.get_max_batch_size())
    assert len(store.search("supply risk", k=2, ticker="AAPL")) == 2


def test_reopen_in_fresh_process_retains_updated_documents_and_ticker_scope(tmp_path):
    store = make_store(tmp_path)
    store.upsert(
        ["a", "b"], ["supply old", "supply other"], [{"ticker": "AAPL"}, {"ticker": "MSFT"}]
    )
    store.upsert(["a"], ["supply updated"], [{"ticker": "AAPL"}])
    code = """
import numpy as np
from policypilot.retrieval.local_chroma import LocalChromaVectorStore
class Embedder:
    def encode(self, texts, **kwargs):
        return np.array([[1., 0., 1.] for _ in texts])
import sys
store = LocalChromaVectorStore(persist_dir=sys.argv[1], embedder=Embedder())
assert store.count() == 2
results = store.search('supply', k=5, ticker='AAPL')
assert len(results) == 1
assert results[0].text == 'supply updated'
assert results[0].metadata == {'ticker': 'AAPL'}
assert store.search('supply', ticker='NONE') == []
"""
    env = {**os.environ, "PYTHONPATH": "src", "HF_HUB_OFFLINE": "1"}
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, env=env, timeout=60)


@pytest.mark.parametrize(
    "ids,texts,metas",
    [
        (["a"], [], [{"ticker": "AAPL"}]),
        (["a", "a"], ["one", "two"], [{"ticker": "AAPL"}] * 2),
        ([], ["one"], []),
    ],
)
def test_invalid_batch_rejected_before_embedding_or_writes(tmp_path, ids, texts, metas):
    embedder = TinyEmbedder()
    store = make_store(tmp_path, embedder)
    with pytest.raises(ValueError):
        store.upsert(ids, texts, metas)
    assert store.count() == 0
    assert embedder.batch_sizes == []


def test_empty_store_and_noop_upsert_do_not_embed(tmp_path):
    embedder = TinyEmbedder()
    store = make_store(tmp_path, embedder)
    store.upsert([], [], [])
    assert store.search("supply") == []
    assert embedder.batch_sizes == []


@pytest.mark.parametrize(
    "query,k", [("", 5), ("   ", 5), ("risk", 0), ("risk", -1), ("risk", True), ("risk", 1.5)]
)
def test_invalid_search_rejected_before_embedding(tmp_path, query, k):
    embedder = TinyEmbedder()
    store = make_store(tmp_path, embedder)
    with pytest.raises(ValueError):
        store.search(query, k=k)
    assert embedder.batch_sizes == []


def test_ingestion_partial_batch_failure_preserves_manifest_and_retry_is_idempotent(
    tmp_path,
    monkeypatch,
):
    from policypilot.ingestion import manifest, pipeline

    filing = {
        "company": "Test Co",
        "filing_date": "2026-01-01",
        "accession_number": "0000000000-26-000001",
    }

    class Client:
        def __init__(self, **kwargs):
            pass

        def get_cik_for_ticker(self, ticker):
            return 1

        def get_recent_10k(self, cik):
            return filing

        def download_filing_text(self, filing):
            return "supply risk " * 2600

    class FailingEmbedder(TinyEmbedder):
        def encode(self, texts, **kwargs):
            if self.batch_sizes:
                raise RuntimeError("second embedding batch failed")
            return super().encode(texts, **kwargs)

    store = make_store(tmp_path / "chroma", FailingEmbedder())
    monkeypatch.setattr(store._client, "get_max_batch_size", lambda: 2)
    monkeypatch.setattr(pipeline, "EdgarClient", Client)
    monkeypatch.setattr(pipeline, "get_vector_store", lambda: store)
    monkeypatch.setattr(pipeline, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(pipeline, "DATA_DIR", tmp_path)
    monkeypatch.setattr(manifest, "MANIFEST_PATH", tmp_path / "manifest.json")
    previous = dict(filing, accession_number="0000000000-25-000001")
    manifest.record_filing("TST", previous)
    with pytest.raises(RuntimeError, match="second embedding batch failed"):
        pipeline.run_ingestion(["TST"])
    assert store.count() == 2  # Earlier batches are not rolled back.
    assert manifest.load_manifest()["TST"]["accession_number"] == previous["accession_number"]
    store._embedder = TinyEmbedder()
    count = pipeline.run_ingestion(["TST"])
    assert count > 2
    assert store.count() == count
    assert pipeline.run_ingestion(["TST"]) == count
    assert store.count() == count
    assert manifest.load_manifest()["TST"]["accession_number"] == filing["accession_number"]
    assert all(r.metadata["ticker"] == "TST" for r in store.search("supply", ticker="TST"))
