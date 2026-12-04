from types import SimpleNamespace

import pytest

from policypilot.ingestion import manifest, pipeline

FILING = {
    "company": "Test Co",
    "filing_date": "2026-01-01",
    "accession_number": "0000000000-26-000001",
}


@pytest.fixture
def ingestion(tmp_path, monkeypatch):
    state = SimpleNamespace(text="sample filing text", error=None, calls=[], lookups=[])

    class Client:
        def __init__(self, user_agent):
            pass

        def get_cik_for_ticker(self, ticker):
            state.lookups.append(ticker)
            return 1

        def get_recent_10k(self, cik):
            return dict(FILING)

        def download_filing_text(self, filing):
            return state.text

    class Store:
        def upsert(self, **payload):
            # Verify the manifest does not claim success during the provider write.
            state.manifest_at_write = manifest.load_manifest()
            state.calls.append(payload)
            if state.error:
                raise state.error

    monkeypatch.setattr(pipeline, "EdgarClient", Client)
    monkeypatch.setattr(pipeline, "get_vector_store", Store)
    monkeypatch.setattr(pipeline, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(pipeline, "DATA_DIR", tmp_path)
    monkeypatch.setattr(manifest, "MANIFEST_PATH", tmp_path / "manifest.json")
    return state


def test_success_records_manifest_only_after_indexing(ingestion):
    assert pipeline.run_ingestion(["TST"]) == 1
    assert ingestion.manifest_at_write == {}
    assert manifest.load_manifest()["TST"]["accession_number"] == FILING["accession_number"]
    assert ingestion.calls[0]["ids"] == ["TST-0000000000-26-000001-0"]
    assert ingestion.calls[0]["metadatas"][0]["ticker"] == "TST"


def test_failed_indexing_preserves_previous_metadata(ingestion):
    previous = dict(FILING, accession_number="0000000000-25-000002")
    manifest.record_filing("TST", previous)
    ingestion.error = RuntimeError("provider unavailable")
    with pytest.raises(RuntimeError, match="provider unavailable"):
        pipeline.run_ingestion(["TST"])
    assert manifest.load_manifest()["TST"]["accession_number"] == previous["accession_number"]


def test_retry_after_provider_failure_uses_same_vector_ids(ingestion):
    ingestion.error = RuntimeError("provider unavailable")
    with pytest.raises(RuntimeError):
        pipeline.run_ingestion(["TST"])
    assert manifest.load_manifest() == {}
    ingestion.error = None
    assert pipeline.run_ingestion(["TST"]) == 1
    assert ingestion.calls[0] == ingestion.calls[1]


@pytest.mark.parametrize("text", ["", " \n\t"])
def test_empty_extraction_never_indexes_or_records_metadata(ingestion, text):
    ingestion.text = text
    with pytest.raises(ValueError, match="No filing text"):
        pipeline.run_ingestion(["TST"])
    assert ingestion.calls == []
    assert manifest.load_manifest() == {}


def test_empty_ticker_list_does_not_initialize_external_clients(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("External client initialized for empty input")

    monkeypatch.setattr(pipeline, "EdgarClient", forbidden)
    monkeypatch.setattr(pipeline, "get_vector_store", forbidden)
    assert pipeline.run_ingestion([]) == 0


def test_tickers_are_normalized_and_deduplicated(ingestion):
    assert pipeline.run_ingestion([" tst ", "TST", "brk-b"]) == 2
    assert ingestion.lookups == ["TST", "BRK-B"]


@pytest.mark.parametrize("symbol", ["", " ", "../escape", "a/b", "a\\b"])
def test_invalid_tickers_fail_before_lookup(ingestion, symbol):
    with pytest.raises(ValueError, match="Tickers"):
        pipeline.run_ingestion([symbol])
    assert ingestion.lookups == []
    assert ingestion.calls == []


def test_default_tickers_only_used_for_none(ingestion, monkeypatch):
    monkeypatch.setattr(pipeline, "DEFAULT_TICKERS", ["TST"])
    assert pipeline.run_ingestion() == 1
    assert ingestion.lookups == ["TST"]


def test_malformed_accession_never_writes_raw_or_index(ingestion, monkeypatch, tmp_path):
    monkeypatch.setitem(FILING, "accession_number", "../../escape")
    with pytest.raises(ValueError, match="accession"):
        pipeline.run_ingestion(["TST"])
    assert ingestion.calls == []
    assert list(pipeline.RAW_DIR.iterdir()) == []


def test_later_ticker_failure_keeps_earlier_success(ingestion, monkeypatch):
    original = pipeline.record_filing

    def record_then_fail_next(ticker, filing):
        original(ticker, filing)
        ingestion.error = RuntimeError("second write failed")

    monkeypatch.setattr(pipeline, "record_filing", record_then_fail_next)
    with pytest.raises(RuntimeError, match="second write failed"):
        pipeline.run_ingestion(["TST", "OTHER"])
    assert set(manifest.load_manifest()) == {"TST"}
