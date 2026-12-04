import pytest

from policypilot.ingestion.chunker import _split_text, chunk_filing

FILING = {
    "company": "Test Co",
    "filing_date": "2026-01-01",
    "accession_number": "0000000000-26-000001",
}


def test_chunk_filing_splits_long_text():
    text = " ".join(f"word{i}" for i in range(3000))
    chunks = chunk_filing("TST", FILING, text)
    assert len(chunks) > 1
    assert all(c.ticker == "TST" for c in chunks)
    assert all(c.company == "Test Co" for c in chunks)
    assert chunks[0].id == "TST-0000000000-26-000001-0"


def test_chunk_filing_empty_text_returns_no_chunks():
    assert chunk_filing("TST", FILING, "") == []


def test_chunk_filing_short_text_returns_single_chunk():
    chunks = chunk_filing("TST", FILING, "short filing text")
    assert len(chunks) == 1
    assert chunks[0].text == "short filing text"


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (2, 2), (2, 3), (2, -1)])
def test_invalid_windows_fail_instead_of_looping(size, overlap):
    with pytest.raises(ValueError):
        _split_text("one two three", size, overlap)


def test_overlapping_windows_preserve_content_and_terminate():
    assert _split_text("one two three four five six", 3, 1) == [
        "one two three", "three four five", "five six"
    ]
