# PolicyPilot

PolicyPilot answers questions about regulatory filings using an agentic retrieval
workflow. It fetches SEC 10-K filings, splits them into citation-friendly chunks,
and supports local Chroma or Databricks Vector Search storage. The supplied
application uses LangGraph and exposes a Streamlit interface.

## Architecture

![PolicyPilot ingestion and question-answering architecture](docs/images/architecture.png)

The diagram shows the implemented local flow and configured Databricks alternatives.
The separate Databricks seed notebook supplies its index; the generic ingestion
pipeline cannot write to the Databricks vector backend. Citation checks are structural.

## Current delivery

The first segment makes ingestion completion truthful and adds offline checks:

- Filing metadata is recorded only after vector indexing succeeds.
- Failed indexing preserves the last successful filing metadata. Retries use the
  same chunk IDs for unchanged input.
- Empty text and unsafe ticker/accession inputs fail before indexing or writing
  filing metadata. An explicit empty ticker list performs no ingestion.
- Manifest replacement is atomic, so a failed write does not truncate the
  previous JSON file.
- Chunk windows reject invalid sizes and overlaps instead of looping forever.
- Default CI runs without provider credentials or embedding-model downloads.

The agent also rejects malformed plans instead of silently broadening retrieval.
Scoped context excludes mismatched or missing ticker metadata, even when a backend
ignores its filter. Answers must use existing source numbers and cite each sentence
or bullet. A valid citation is a format/range check, not proof that a source supports
a claim. See [agent checks and limits](docs/AGENT_CHECKS.md).

## Offline checks

Use Python 3.11 or 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install pytest requests beautifulsoup4 python-dotenv 'langgraph>=0.2.60' ruff build 'chromadb>=0.5.20'
python -m pytest tests/test_chunker.py tests/test_ingestion.py tests/test_manifest.py tests/test_agent_graph.py tests/test_agent_tools.py tests/test_eval_adapter.py tests/test_local_store.py tests/test_databricks_store.py -q
ruff check src/policypilot/ingestion src/policypilot/agent src/policypilot/eval/agent_eval.py src/policypilot/retrieval/local_chroma.py src/policypilot/retrieval/databricks_vector_search.py scripts/smoke_wheel.py tests/test_chunker.py tests/test_ingestion.py tests/test_manifest.py tests/test_agent_graph.py tests/test_agent_tools.py tests/test_eval_adapter.py tests/test_local_store.py tests/test_databricks_store.py
python -m build --wheel
python scripts/smoke_wheel.py dist/*.whl
```

These tests exercise the real ingestion, manifest and compiled LangGraph with
controlled SEC, model and vector clients. They do not call providers or download
an embedding model. The local-store tests use real on-disk Chroma with small
deterministic vectors, including a fresh-process restart and ingestion retry.
The supplied semantic retrieval tests in `tests/test_retrieval.py` still require
the real sentence-transformers model and remain a separate validation layer.
Evaluation adapter tests use controlled tracing modules, not the real MLflow SDK
or hosted judges.

## Local retrieval reliability

Local ingestion splits embeddings and writes into batches of at most 256 chunks,
within Chroma's reported request limit. This prevents long filings from exceeding
the provider batch limit and bounds each embedding call. Upserts reject mismatched
list lengths and duplicate IDs before embedding. Empty stores return no results
without embedding; searches reject blank queries and invalid result counts.
See [retrieval verification and limits](docs/RETRIEVAL_CHECKS.md).

## Databricks adapter and packaged runtime

Databricks responses are decoded by manifest column names. Missing fields,
malformed rows, empty source metadata and nonfinite scores raise an error instead
of becoming empty or misattributed evidence. Request validation runs before
embedding or provider calls. Controlled-response tests cover the adapter through
the real graph; they do not establish live SDK or workspace compatibility.
The installed-wheel smoke uses real persistent Chroma and a compiled graph from
outside the checkout, with deterministic embeddings and a controlled model.
See [delivery handoff](docs/DELIVERY_HANDOFF.md) for evidence and remaining work.

## Running the supplied application

Install the project dependencies with `python -m pip install -e .`, configure a
local `.env` using `.env.example`, ingest with
`python -m policypilot.ingestion.pipeline`, then run
`streamlit run src/policypilot/app/streamlit_app.py`.

Ingestion contacts SEC and downloads an embedding model for local retrieval. The
agent requires a configured LLM provider. Review the supplied
[deployment guide](docs/DEPLOYMENT_GUIDE.md) before provisioning cloud services.
Live evaluation and deployment workflows are manual; neither runs on a PR.

## Delivery scope and limits

See the [three-day delivery plan](docs/DELIVERY_PLAN.md). The manifest uses atomic
replacement but does not serialize concurrent writers. Vector writes and local
metadata are not one transaction. A provider may partially write before failing;
the manifest remains unchanged and retry reconciliation depends on that backend.
Raw text can remain after a failed index write. Old vectors are not removed when
a filing changes or becomes shorter. SEC networking, real embeddings, Groq,
Databricks, the UI and cloud deployment have not been verified in this segment.

See [source attribution](SOURCE_ATTRIBUTION.md) and the retained
[upstream README](docs/UPSTREAM_README.md). Based on the Krish Naik Academy
PolicyPilot project and the source by yashprogrammer.
