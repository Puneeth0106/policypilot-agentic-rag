# PolicyPilot

PolicyPilot answers questions about regulatory filings using an agentic retrieval
workflow. It fetches SEC 10-K filings, splits them into citation-friendly chunks,
and supports local Chroma or Databricks Vector Search storage. The supplied
application uses LangGraph and exposes a Streamlit interface.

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

## Offline checks

Use Python 3.11 or 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install pytest requests beautifulsoup4 python-dotenv ruff build
python -m pytest tests/test_chunker.py tests/test_ingestion.py tests/test_manifest.py -q
ruff check src/policypilot/ingestion tests/test_chunker.py tests/test_ingestion.py tests/test_manifest.py
python -m build --wheel
```

These tests exercise the real ingestion and manifest code with fake SEC and
vector clients. They do not call providers. Full agent and embedding tests from
the source project remain separate from this first segment's validation.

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
