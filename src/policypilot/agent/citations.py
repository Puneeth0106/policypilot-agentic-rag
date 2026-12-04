"""Conservative citation syntax and source-range checks, not semantic entailment."""

from __future__ import annotations

import re

CITATION_RE = re.compile(r"\[([0-9]+)\]")
_CITED_END = re.compile(r"(?:\[[0-9]+\]\s*)+[.!?]?\s*$")
_BULLET = re.compile(r"^\s*(?:[-*+]|[0-9]+[.)])\s+")


def has_valid_citations(answer: str, source_count: int) -> bool:
    """Require real source numbers and a trailing citation on every text segment.

    Sentences and newline-separated bullets are checked separately. This gate
    deliberately rejects ambiguous formatting. It cannot establish that a source
    supports the claim or that the answer addresses the question.
    """
    if not isinstance(answer, str) or source_count < 1:
        return False
    references = CITATION_RE.findall(answer)
    allowed = {str(number) for number in range(1, source_count + 1)}
    if not references or any(reference not in allowed for reference in references):
        return False
    # Reject malformed bracket references alongside otherwise valid citations.
    without_citations = CITATION_RE.sub("", answer)
    if "[" in without_citations or "]" in without_citations:
        return False
    for line in answer.strip().splitlines():
        line = _BULLET.sub("", line.strip())
        if not line:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            if not _CITED_END.search(sentence):
                return False
            if not any(character.isalnum() for character in CITATION_RE.sub("", sentence)):
                return False
    return True
