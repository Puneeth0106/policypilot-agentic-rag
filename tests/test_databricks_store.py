"""Adapter contract checks with controlled provider responses, not live Databricks."""

import copy
from unittest.mock import Mock

import numpy as np
import pytest

from policypilot.agent.graph import ask
from policypilot.retrieval.databricks_vector_search import (
    RESULT_COLUMNS,
    DatabricksVectorSearchStore,
)
from tests.test_agent_graph import FakeLLM

VALUES = ["chunk-1", "Apple reports supply risk.", "AAPL", "Apple Inc.", "2025-11-01", "acc-1", 0.9]


def response(columns=None):
    columns = columns or [*RESULT_COLUMNS, "score"]
    record = dict(zip([*RESULT_COLUMNS, "score"], VALUES, strict=True))
    return {
        "manifest": {"columns": [{"name": col} for col in columns]},
        "result": {"data_array": [[record[col] for col in columns]]},
    }


def store_for(raw):
    store = object.__new__(DatabricksVectorSearchStore)
    store._index = Mock()
    store._index.similarity_search.return_value = raw
    store._embedder = Mock()
    store._embedder.encode.return_value = np.array([[1.0, 0.0]])
    return store


def test_reordered_columns_keep_citations_bound_to_correct_filing():
    raw = response(
        ["score", "ticker", "text", "accession_number", "chunk_id", "filing_date", "company"]
    )
    store = store_for(raw)
    result = ask(FakeLLM("Apple reports supply risk [1]."), store, "Apple supply risk?")
    assert result["grounded"] is True
    source = result["results"][0]
    assert source.text == VALUES[1]
    assert source.score == 0.9
    assert source.metadata == dict(zip(RESULT_COLUMNS[2:], VALUES[2:6], strict=True))
    assert store._index.similarity_search.call_args.kwargs == {
        "query_vector": [1.0, 0.0],
        "columns": RESULT_COLUMNS,
        "num_results": 5,
        "filters": {"ticker": "AAPL"},
    }


def test_standard_response_and_unscoped_search():
    store = store_for(response())
    assert store.search("supply risk", k=1)[0].text == VALUES[1]
    assert "filters" not in store._index.similarity_search.call_args.kwargs


@pytest.mark.parametrize(
    "query,k",
    [("", 1), ("  ", 1), (None, 1), ("risk", 0), ("risk", -1), ("risk", True), ("risk", 1.5)],
)
def test_invalid_requests_do_not_embed_or_call_provider(query, k):
    store = store_for(response())
    with pytest.raises(ValueError):
        store.search(query, k=k)
    store._embedder.encode.assert_not_called()
    store._index.similarity_search.assert_not_called()


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        {"result": {}},
        {"result": {"data_array": []}},
        {"manifest": {}, "result": {"data_array": []}},
    ],
)
def test_missing_response_fields_fail_closed(raw):
    with pytest.raises(ValueError, match="Invalid Vector Search response"):
        store_for(raw).search("risk")


def test_empty_response_requires_valid_manifest():
    raw = response()
    raw["result"]["data_array"] = []
    assert store_for(raw).search("risk") == []


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "missing",
        "short",
        "extra",
        "nan",
        "inf",
        "bad_score",
        "bool_score",
        "null_text",
        "blank_text",
        "null_ticker",
        "bad_metadata",
        "null_rows",
    ],
)
def test_invalid_rows_and_schema_raise_without_partial_results(mutation):
    raw = copy.deepcopy(response())
    row = raw["result"]["data_array"][0]
    if mutation == "duplicate":
        raw["manifest"]["columns"][0]["name"] = "text"
    elif mutation == "missing":
        raw["manifest"]["columns"][0]["name"] = "other"
    elif mutation == "short":
        row.pop()
    elif mutation == "extra":
        row.append("unexpected")
    elif mutation in {"nan", "inf", "bad_score", "bool_score"}:
        row[-1] = {
            "nan": float("nan"),
            "inf": float("inf"),
            "bad_score": "bad",
            "bool_score": True,
        }[mutation]
    elif mutation == "null_text":
        row[1] = None
    elif mutation == "blank_text":
        row[1] = " "
    elif mutation == "null_ticker":
        row[2] = None
    elif mutation == "bad_metadata":
        row[3] = {"unexpected": "object"}
    elif mutation == "null_rows":
        raw["result"]["data_array"] = None
    if mutation != "null_rows":
        raw["result"]["data_array"].insert(0, VALUES.copy())
    with pytest.raises(ValueError, match="Invalid Vector Search response"):
        store_for(raw).search("risk")


def test_provider_error_propagates_without_becoming_empty_success():
    store = store_for(response())
    store._index.similarity_search.side_effect = RuntimeError("provider unavailable")
    with pytest.raises(RuntimeError, match="provider unavailable"):
        store.search("risk")


def test_delta_sync_store_still_does_not_accept_generic_ingestion():
    with pytest.raises(NotImplementedError):
        store_for(response()).upsert(["a"], ["text"], [{}])
