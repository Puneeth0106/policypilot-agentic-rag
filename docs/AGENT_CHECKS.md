# Agent checks and limits

The agent runs a real LangGraph plan, retrieve, answer and verify sequence.

## Planning and scope

Planning must return a JSON object containing a nonempty string `search_query`
and explicit `ticker`. A ticker can be `null` for a corpus-wide question, or a
supported ticker from the configured list. Ticker strings are trimmed and
uppercased. Malformed JSON, missing fields, wrong types and unsupported ticker
values produce a refusal without vector search or answer-model invocation.

A valid ticker is passed to the vector backend, then checked again on returned
metadata before the chunks reach the answer model. Missing/mismatched ticker
metadata and empty text are excluded. Numbering is assigned after filtering so
the model and the UI refer to the same result list.

These checks are not authorization or tenant isolation. A well-formed model plan
can still choose the wrong supported ticker or an inappropriate `null` scope.
The configured ticker list does not prove those tickers have been ingested.

## Citation acceptance

An answer must contain canonical source labels such as `[1]` through `[N]`, where
N is the number of supplied chunks. Zero, padded labels, nonexistent source
numbers and malformed brackets are rejected. Each sentence or newline-separated
bullet must end with a citation, optionally followed by final punctuation. Empty
answers and citation-only answers are rejected. Invalid answers are replaced by
the existing refusal message.

This conservative parser can refuse otherwise supported answers with headings,
unusual punctuation or abbreviations. It does not prove entailment, factual
correctness, relevance or resistance to instructions embedded in retrieved text.
The public `grounded` state field is retained for compatibility and means these
structural source checks passed. A syntactically cited false claim can still pass;
users must verify claims against the sources.

## Validation

Offline regressions use the real compiled graph with controlled model and vector
clients. They cover invalid references, uncited sentences, malformed/unknown-scope
plans, legitimate corpus-wide plans, mixed-company backend results, normalized
scope, numbered bullets and invalid questions. Tool tests cover context numbering,
empty chunks, missing ticker metadata and backend limit violations. The original
agent tests remain part of CI. Provider calls, semantic quality, real embeddings
and real vector/backend integrations are separate validation layers.

The evaluation tracing adapter now forwards the ticker to its inner store. This
avoids a scoped-search signature error and preserves filters in evaluation runs.
Its regressions invoke the real adapter and graph with controlled tracing modules;
they do not validate the MLflow SDK, hosted judges or trace persistence.
