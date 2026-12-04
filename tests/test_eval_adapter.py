"""Exercise the real eval adapter with controlled tracing, not the MLflow SDK."""

import importlib
import sys
from types import SimpleNamespace

import pytest

from policypilot.agent.graph import CITATION_RE
from tests.test_agent_graph import SAMPLE_RESULT, FakeLLM, FakeStore


@pytest.fixture
def evaluator(monkeypatch):
    def trace(**kwargs):
        return lambda function: function

    active_span = SimpleNamespace(set_outputs=lambda output: outputs.extend(output))
    outputs = []
    entities = SimpleNamespace(
        Document=lambda **kwargs: kwargs,
        SpanType=SimpleNamespace(RETRIEVER="retriever", AGENT="agent"),
    )
    scorers = SimpleNamespace(
        RelevanceToQuery=object,
        RetrievalGroundedness=object,
        Safety=object,
        scorer=lambda function: function,
    )
    tracing = SimpleNamespace(trace=trace, get_current_active_span=lambda: active_span)
    monkeypatch.setitem(sys.modules, "mlflow", tracing)
    monkeypatch.setitem(sys.modules, "mlflow.entities", entities)
    monkeypatch.setitem(sys.modules, "mlflow.genai", SimpleNamespace(scorers=scorers))
    monkeypatch.setitem(sys.modules, "mlflow.genai.scorers", scorers)
    name = "policypilot.eval.agent_eval"
    monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module(name)
    yield module, outputs
    sys.modules.pop(name, None)


def test_eval_search_forwards_ticker_scope_and_emits_documents(evaluator):
    module, outputs = evaluator
    backend = FakeStore([SAMPLE_RESULT])
    result = module._TracedVectorStore(backend).search("risk", k=1, ticker="AAPL")
    assert backend.last_ticker == "AAPL"
    assert result == [SAMPLE_RESULT]
    assert outputs[0]["metadata"]["ticker"] == "AAPL"


def test_eval_prediction_runs_scoped_graph_without_adapter_type_error(evaluator):
    module, outputs = evaluator
    backend = FakeStore([SAMPLE_RESULT])
    predict = module._build_predict_fn(FakeLLM("Supplier risk [1]."), backend)
    assert predict("What risks does Apple disclose?") == "Supplier risk [1]."
    assert backend.last_ticker == "AAPL"
    assert len(outputs) == 1


def test_citation_pattern_remains_available_for_existing_eval_imports(evaluator):
    module, _ = evaluator
    assert CITATION_RE.search("Supplier risk [1].")
    assert module.citation_present("Supplier risk [1].") is True
    assert module.citation_present("Supplier risk.") is False
