# Delivery handoff

PolicyPilot has completed the three planned software segments: ingestion
reliability, agent scope/citation checks, and retrieval/runtime delivery. The
repository remains private because the supplied source did not include a license.
Original credit is retained in SOURCE_ATTRIBUTION.md. Deployment is unverified.

## Databricks response boundary

The adapter now maps rows using the response manifest. A reordered column list
must retain the correct text, company, ticker, date, accession and score. Missing
fields, duplicate columns, malformed rows, blank source fields and nonfinite
scores raise a generic validation error. No partially decoded evidence is returned.
Provider exceptions still propagate; an outage does not become an empty corpus.
Blank queries and invalid result counts fail before embedding/provider calls.

The manifest mapping follows the [official Azure Databricks example](https://learn.microsoft.com/en-us/azure/databricks/dev-tools/databricks-apps/vector-search).
Request arguments follow the [Vector Search SDK reference](https://api-docs.databricks.com/python/vector-search/databricks.vector_search.html).
These references establish the response/request contract, not live compatibility
with an account, SDK version, configured index or permissions.

## Verification

- Local Python 3.12: 116 offline regressions pass, including 30 new controlled
  Databricks response/request tests. Before the fix, 26 new cases failed.
- Reordered-response coverage runs through the real compiled LangGraph and checks
  the source metadata and forwarded ticker filter. Other cases cover successful
  normal/empty responses, schema failures and provider errors.
- Real Chroma storage covers batching, persistence, fresh-process restart,
  updates, ticker scope and ingestion failure/retry with deterministic embeddings.
- A wheel is built, installed without dependencies into a disposable directory,
  then imported from outside the checkout. The smoke runs real persistent Chroma
  and the compiled graph with a controlled model and deterministic vectors.
  This checks packaged code with the test environment's dependencies. It does
  not validate a complete production dependency install or Streamlit startup.
- CI runs the same tests, lint, wheel build and installed-wheel smoke on Python
  3.11 and 3.12. Checkout v5 and setup-python v6 use supported Node 24 runtimes.
- The README links the existing code-grounded architecture PNG. Its original
  working-copy edits are preserved; only a copy is included in this delivery.

## Remaining limits

No live SEC request, embedding model, Groq, Databricks SDK/workspace, real MLflow,
Streamlit interaction, container or deployment validation was performed. The
Databricks constructor and authentication are outside controlled-response tests.
The generic ingestion path cannot write to the Delta-sync backend; use and verify
the separate seed notebook with configured workspace resources.

Citation checks prove structure, source-number range and sentence coverage, not
factual support. Ticker filters are not authentication or tenant isolation.
Conservative citation parsing may reject valid prose. Local Chroma and Databricks
scores are backend values, not calibrated confidence or equivalent scales.

Vector writes and manifest writes are not one transaction. Partial vectors can
remain searchable after failure, concurrent manifest writers are not serialized,
and changed/shorter filings leave stale vector IDs. Identical retries are tested;
rollback and concurrent isolation are not. Input/chunk memory is not globally
bounded. Dependency versions remain broadly constrained.

## Next work

After the third completed work date and final reviewed PR, leave PolicyPilot at
four opened workflow PRs. Start Clothing Store FDE on the following run after its
source/license and duplicate audit. Atlas and Incident Response remain complete.
Further PolicyPilot deployment or production hardening needs separate scope.
