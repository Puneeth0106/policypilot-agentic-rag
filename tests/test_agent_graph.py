import json

import pytest

from policypilot.agent.graph import REFUSAL_MESSAGE, ask
from policypilot.retrieval.base import SearchResult


class FakeStore:
    def __init__(self, results: list[SearchResult]):
        self._results = results
        self.last_ticker: str | None = "unset"

    def upsert(self, ids, texts, metadatas):
        pass

    def search(self, query: str, k: int = 5, ticker: str | None = None) -> list[SearchResult]:
        self.last_ticker = ticker
        return self._results[:k]


class FakeLLM:
    def __init__(
        self, answer: str, search_query: str = "supply chain risk", ticker: str | None = "AAPL"
    ):
        self._answer = answer
        self._search_query = search_query
        self._ticker = ticker

    def complete(self, system: str, messages: list[dict]) -> str:
        if system.startswith("You turn a user's question"):
            return json.dumps({"search_query": self._search_query, "ticker": self._ticker})
        if system.startswith("You are PolicyPilot"):
            return self._answer
        raise AssertionError(f"Unexpected system prompt: {system[:50]!r}")


SAMPLE_RESULT = SearchResult(
    text="Apple's 10-K discusses reliance on a limited number of suppliers.",
    score=0.9,
    metadata={
        "ticker": "AAPL",
        "company": "Apple Inc.",
        "filing_date": "2025-11-01",
        "accession_number": "acc-1",
    },
)


def test_agent_returns_grounded_answer_with_citation():
    store = FakeStore([SAMPLE_RESULT])
    llm = FakeLLM(answer="Apple discloses supplier concentration risk [1].")

    result = ask(llm, store, "What supply chain risks does Apple disclose?")

    assert result["grounded"] is True
    assert result["final_answer"] == "Apple discloses supplier concentration risk [1]."


def test_agent_refuses_when_answer_has_no_citation():
    store = FakeStore([SAMPLE_RESULT])
    llm = FakeLLM(answer="Apple discloses supplier concentration risk.")  # no [1]

    result = ask(llm, store, "What supply chain risks does Apple disclose?")

    assert result["grounded"] is False
    assert result["final_answer"] == REFUSAL_MESSAGE


def test_agent_refuses_when_no_results_retrieved():
    store = FakeStore([])
    llm = FakeLLM(answer="This should never be returned [1].", ticker=None)

    result = ask(llm, store, "What is the capital of France?")

    assert result["grounded"] is False
    assert result["final_answer"] == REFUSAL_MESSAGE
    assert store.last_ticker is None


def test_agent_scopes_retrieval_to_resolved_ticker():
    """Regression test: the plan step resolving a ticker must actually reach the vector
    search call ,  otherwise retrieval can return another company's chunks entirely, which
    is exactly what happened in production once the corpus grew past a handful of tickers."""
    store = FakeStore([SAMPLE_RESULT])
    llm = FakeLLM(answer="Apple discloses supplier concentration risk [1].", ticker="AAPL")

    ask(llm, store, "What supply chain risks does Apple disclose?")

    assert store.last_ticker == "AAPL"


class PlannedLLM:
    def __init__(self, plan, answer="Apple discloses supplier risk [1]."):
        self.plan = plan
        self.answer = answer
        self.answer_calls = 0

    def complete(self, system, messages):
        if system.startswith("You turn a user's question"):
            return self.plan
        self.answer_calls += 1
        self.answer_system = system
        return self.answer


@pytest.mark.parametrize(
    "answer",
    [
        "Apple discloses supplier risk [999].",
        "Apple discloses supplier risk [0].",
        "Apple discloses supplier risk [01].",
        "Apple discloses supplier risk [1]. More claims [2].",
        "Uncited factual claim. Apple discloses supplier risk [1].",
        "Uncited factual claim\nApple discloses supplier risk [1].",
        "Apple discloses supplier risk [bad] [1].",
        "[1]",
    ],
)
def test_invalid_or_partial_citations_refuse(answer):
    result = ask(FakeLLM(answer), FakeStore([SAMPLE_RESULT]), "Apple supply risk?")
    assert result["grounded"] is False
    assert result["final_answer"] == REFUSAL_MESSAGE


@pytest.mark.parametrize(
    "answer",
    [
        "Apple discloses supplier risk [1].",
        "Apple discloses supplier risk [1]. Apple has supplier concentration [1].",
        "- Apple discloses supplier risk [1].\n- Apple has supplier concentration [1].",
        "1. Apple discloses supplier risk [1].\n2. Apple has supplier concentration [1].",
    ],
)
def test_cited_sentences_and_bullets_are_returned(answer):
    result = ask(FakeLLM(answer), FakeStore([SAMPLE_RESULT]), "Apple supply risk?")
    assert result["grounded"] is True
    assert result["final_answer"] == answer


@pytest.mark.parametrize(
    "plan",
    [
        "not JSON",
        "[]",
        "null",
        "true",
        '"AAPL"',
        '{"search_query":"risk","ticker":"UNKNOWN"}',
        '{"search_query":"risk","ticker":false}',
        '{"search_query":"risk","ticker":["AAPL"]}',
        '{"search_query":42,"ticker":"AAPL"}',
        '{"search_query":" ","ticker":"AAPL"}',
        '{"search_query":"risk"}',
        '{"ticker":"AAPL"}',
    ],
)
def test_malformed_or_unknown_scope_plan_refuses_without_search(plan):
    llm = PlannedLLM(plan)
    store = FakeStore([SAMPLE_RESULT])
    result = ask(llm, store, "Apple supply risk?")
    assert result["final_answer"] == REFUSAL_MESSAGE
    assert store.last_ticker == "unset"
    assert llm.answer_calls == 0


def test_backend_scope_leak_is_filtered_before_context_or_answer():
    wrong_company = SearchResult("Other company's risk", 0.99, {"ticker": "MSFT"})
    llm = PlannedLLM('{"search_query":"risk","ticker":"AAPL"}')
    result = ask(llm, FakeStore([wrong_company]), "Apple supply risk?")
    assert result["results"] == []
    assert result["grounded"] is False
    assert llm.answer_calls == 0


def test_valid_null_scope_can_search_across_companies():
    llm = PlannedLLM('{"search_query":"risk","ticker":null}')
    store = FakeStore([SAMPLE_RESULT])
    result = ask(llm, store, "What risks appear in the corpus?")
    assert store.last_ticker is None
    assert result["grounded"] is True


def test_mixed_backend_results_never_send_other_company_to_answer_model():
    wrong = SearchResult("Other company secret text", 0.99, {"ticker": "MSFT"})
    llm = PlannedLLM('{"search_query":"risk","ticker":" aapl "}')
    store = FakeStore([wrong, SAMPLE_RESULT])
    result = ask(llm, store, "Apple supply risk?")
    assert store.last_ticker == "AAPL"
    assert result["results"] == [SAMPLE_RESULT]
    assert result["grounded"] is True
    assert "Other company secret text" not in llm.answer_system
    assert "[1] Apple Inc." in llm.answer_system


def test_multiple_real_source_numbers_are_allowed():
    result = ask(
        FakeLLM("Apple discloses supplier risk [1][2]."),
        FakeStore([SAMPLE_RESULT, SAMPLE_RESULT]),
        "Apple supply risk?",
    )
    assert result["grounded"] is True


@pytest.mark.parametrize("question", ["", " \n", None, 42])
def test_invalid_questions_fail_before_model_call(question):
    llm = PlannedLLM("must never be used")
    with pytest.raises(ValueError, match="question"):
        ask(llm, FakeStore([]), question)
