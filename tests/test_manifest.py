import json

import pytest

from policypilot.ingestion import manifest

FILING = {"company": "Test Co", "filing_date": "2026-01-01", "accession_number": "acc-1"}


@pytest.fixture
def path(tmp_path, monkeypatch):
    target = tmp_path / "data" / "manifest.json"
    monkeypatch.setattr(manifest, "MANIFEST_PATH", target)
    return target


def test_records_preserve_other_tickers(path):
    manifest.record_filing("FIRST", FILING)
    manifest.record_filing("SECOND", dict(FILING, company="Second Co"))
    assert set(manifest.load_manifest()) == {"FIRST", "SECOND"}
    assert manifest.load_manifest()["SECOND"]["form"] == "10-K"
    assert sorted(p.name for p in path.parent.iterdir()) == ["manifest.json"]


def test_replace_failure_preserves_original_and_cleans_temporary_file(path, monkeypatch):
    manifest.record_filing("FIRST", FILING)
    before = path.read_bytes()

    def fail_replace(source, target):
        raise OSError("replace failed")

    monkeypatch.setattr(manifest.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        manifest.record_filing("SECOND", FILING)
    assert path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == ["manifest.json"]


def test_corrupt_manifest_is_not_silently_overwritten(path):
    path.parent.mkdir(parents=True)
    path.write_text("{broken")
    with pytest.raises(json.JSONDecodeError):
        manifest.record_filing("FIRST", FILING)
    assert path.read_text() == "{broken"
