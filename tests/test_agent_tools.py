import pytest

from policypilot.agent.tools import format_context, retrieve
from policypilot.retrieval.base import SearchResult


class Backend:
    def __init__(self, results):
        self.results = results

    def search(self, query, k=5, ticker=None):
        self.request = (query, k, ticker)
        return self.results


def test_scope_filter_keeps_only_matching_company_and_reindexes_context():
    wrong = SearchResult("Other company text", 0.99, {"ticker": "MSFT"})
    right = SearchResult("Apple text", 0.8, {"ticker": "AAPL", "company": "Apple"})
    backend = Backend([wrong, right])
    results = retrieve(backend, "supplier risk", k=5, ticker="AAPL")
    assert results == [right]
    assert backend.request == ("supplier risk", 5, "AAPL")
    context = format_context(results)
    assert context.startswith("[1] Apple")
    assert "Other company text" not in context


@pytest.mark.parametrize("text", ["", " \n", None])
def test_empty_or_invalid_chunk_text_is_not_context(text):
    backend = Backend([SearchResult(text, 0.9, {"ticker": "AAPL"})])
    assert retrieve(backend, "risk", ticker="AAPL") == []


def test_missing_ticker_metadata_cannot_bypass_scoped_retrieval():
    backend = Backend([SearchResult("text", 0.9, {}), SearchResult("text", 0.8, None)])
    assert retrieve(backend, "risk", ticker="AAPL") == []


def test_unscoped_results_respect_requested_limit_even_if_backend_ignores_it():
    results = [SearchResult(str(i), 0.9, {}) for i in range(4)]
    assert retrieve(Backend(results), "risk", k=2) == results[:2]


def test_unscoped_context_tolerates_missing_metadata():
    results = retrieve(Backend([SearchResult("Filing text", 0.9, None)]), "risk")
    assert "[1]" in format_context(results)
    assert "Filing text" in format_context(results)
