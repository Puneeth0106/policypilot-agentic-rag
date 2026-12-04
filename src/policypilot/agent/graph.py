"""LangGraph agent: plan -> retrieve -> answer -> verify.

The plan selects a query and optional ticker scope. Verification checks citation
syntax and source ranges. These checks do not prove factual support or relevance.
"""

from __future__ import annotations

import json
from typing import TypedDict

from langgraph.graph import END, StateGraph

from policypilot.agent.citations import CITATION_RE as CITATION_RE
from policypilot.agent.citations import has_valid_citations
from policypilot.agent.llm import LLMClient
from policypilot.agent.tools import filing_metadata, format_context, retrieve
from policypilot.config import DEFAULT_TICKERS
from policypilot.retrieval.base import SearchResult, VectorStore

PLAN_SYSTEM_PROMPT = (
    "You turn a user's question about SEC 10-K filings into a short search query "
    "for a semantic search index over filing text, and detect which company (if any) "
    "the question is about. Known companies (by ticker): " + ", ".join(DEFAULT_TICKERS) + ". "
    "The question may name a company by its ticker symbol OR by its common name (e.g. "
    "'Apple' means AAPL) ,  resolve either form to the ticker symbol.\n\n"
    "Reply with ONLY a JSON object of the form "
    '{"search_query": "<short search query text>", "ticker": "<TICKER or null>"}, '
    "nothing else."
)

ANSWER_SYSTEM_PROMPT = (
    "You are PolicyPilot, a compliance research assistant that answers questions about "
    "SEC 10-K filings using ONLY the numbered context provided below. This is a strict "
    "citation requirement: every sentence containing a factual claim MUST end with a "
    "bracketed citation number like [1] or [2] matching the context item it came from ,  "
    "no other citation style (no footnotes, no parentheses, no 'Source:' lines). "
    "Use plain sentences or one-level bullets, with citations before the final punctuation. "
    "Do not add uncited headings, introductions or source lists. "
    "Example: 'The filing discloses reliance on a limited number of suppliers [1].' "
    "If the context does not contain enough information to answer, say so plainly instead "
    "of guessing ,  never answer from general knowledge.\n\nContext:\n{context}"
)

REFUSAL_MESSAGE = (
    "I don't have enough grounded information in the ingested filings to answer that "
    "confidently. Try rephrasing, or ask about one of the ingested companies."
)


class AgentState(TypedDict, total=False):
    question: str
    search_query: str
    ticker_hint: str | None
    plan_valid: bool
    results: list[SearchResult]
    metadata: dict | None
    draft_answer: str
    final_answer: str
    grounded: bool


def build_graph(llm: LLMClient, store: VectorStore):
    def plan_node(state: AgentState) -> AgentState:
        reply = llm.complete(
            system=PLAN_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": state["question"]}],
        ).strip()
        try:
            parsed = json.loads(reply)
            if not isinstance(parsed, dict):
                raise ValueError("Plan must be an object")
            query = parsed.get("search_query")
            if not isinstance(query, str) or not query.strip() or "ticker" not in parsed:
                raise ValueError("Plan requires a query and explicit ticker scope")
            ticker = parsed["ticker"]
            if ticker is not None:
                if not isinstance(ticker, str) or ticker.strip().upper() not in DEFAULT_TICKERS:
                    raise ValueError("Unknown ticker scope")
                ticker = ticker.strip().upper()
        except ValueError:
            return {"search_query": "", "ticker_hint": None, "plan_valid": False}
        return {"search_query": query.strip(), "ticker_hint": ticker, "plan_valid": True}

    def retrieve_node(state: AgentState) -> AgentState:
        if not state["plan_valid"]:
            return {"results": [], "metadata": None}
        ticker_hint = state.get("ticker_hint")
        results = retrieve(store, state["search_query"], k=5, ticker=ticker_hint)
        metadata = filing_metadata(ticker_hint) if ticker_hint else None
        return {"results": results, "metadata": metadata}

    def answer_node(state: AgentState) -> AgentState:
        context = format_context(state["results"])
        if not context:
            return {"draft_answer": REFUSAL_MESSAGE}
        system = ANSWER_SYSTEM_PROMPT.format(context=context)
        draft = llm.complete(
            system=system, messages=[{"role": "user", "content": state["question"]}]
        )
        return {"draft_answer": draft}

    def verify_node(state: AgentState) -> AgentState:
        draft = state["draft_answer"]
        grounded = has_valid_citations(draft, len(state.get("results", [])))
        final = draft if grounded else REFUSAL_MESSAGE
        return {"final_answer": final, "grounded": grounded}

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_node("verify", verify_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", "verify")
    graph.add_edge("verify", END)

    return graph.compile()


def ask(llm: LLMClient, store: VectorStore, question: str) -> AgentState:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a nonempty string")
    app = build_graph(llm, store)
    return app.invoke({"question": question.strip()})
