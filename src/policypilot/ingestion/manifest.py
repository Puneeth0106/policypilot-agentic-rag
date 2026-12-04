"""Tracks which filings have been ingested. Backs the agent's structured
"filing metadata" tool (agent/tools.py) ,  the retriever handles unstructured text,
this handles the "when was X filed" kind of question a UC function would answer in prod.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from policypilot.config import DATA_DIR

MANIFEST_PATH = DATA_DIR / "manifest.json"


def load_manifest() -> dict[str, dict]:
    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(MANIFEST_PATH.read_text())


def record_filing(ticker: str, filing: dict) -> None:
    manifest = load_manifest()
    manifest[ticker] = {
        "company": filing["company"],
        "filing_date": filing["filing_date"],
        "accession_number": filing["accession_number"],
        "form": "10-K",
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=MANIFEST_PATH.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(manifest, temporary, indent=2)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, MANIFEST_PATH)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
