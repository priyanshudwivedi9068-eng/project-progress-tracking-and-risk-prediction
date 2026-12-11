"""Text normalization and structural sectioning for extracted project PDFs."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List

import nltk


SECTION_KEYWORDS: Dict[str, List[str]] = {
    "overview": [
        "project overview",
        "executive summary",
        "project summary",
        "description",
        "scope",
        "background",
        "objective",
        "objectives",
    ],
    "metadata": [
        "project details",
        "project information",
        "general information",
        "project profile",
        "key details",
    ],
    "schedule": [
        "schedule",
        "timeline",
        "project timeline",
        "dates",
        "duration",
    ],
    "budget": [
        "budget",
        "financial",
        "cost",
        "expenditure",
        "funding",
    ],
    "tasks": [
        "tasks",
        "task list",
        "work breakdown",
        "action items",
        "deliverables",
        "task status",
        "work packages",
    ],
    "milestones": [
        "milestones",
        "milestone schedule",
        "key milestones",
        "phase gates",
    ],
    "resources": [
        "resources",
        "team",
        "staffing",
        "resource allocation",
        "resource utilization",
    ],
    "risks": [
        "risks",
        "issues",
        "blockers",
        "challenges",
        "status notes",
    ],
}


def clean_text(raw_text: str) -> str:
    """Clean extracted PDF text while preserving line structure for tables, lists, and headers."""
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    # Remove non-printable control characters except newline and tab
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", " ", text)
    # Normalize bullet variants
    text = text.replace("\u2022", "- ").replace("\u25cf", "- ").replace("\u25aa", "- ")

    cleaned_lines: List[str] = []
    for line in text.splitlines():
        normalized = re.sub(r"[ \t]+", " ", line).strip()
        # Skip standalone page-number footers like "Page 1 of 4" or "- 2 -"
        if re.fullmatch(r"(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|-?\s*\d+\s*-?)", normalized, flags=re.IGNORECASE):
            continue
        cleaned_lines.append(normalized)

    # Collapse 3+ consecutive blank lines down to 2
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _classify_header(line: str) -> str | None:
    """Identify whether a short line is a known section heading."""
    stripped = re.sub(r"^[\d.\-:\s]+", "", line).strip().rstrip(":").lower()
    if not stripped or len(stripped) > 65:
        return None

    for section_name, keywords in SECTION_KEYWORDS.items():
        for kw in keywords:
            if stripped == kw or stripped.startswith(kw + " ") or stripped.endswith(" " + kw):
                return section_name
    return None


def split_into_sections(cleaned_text: str) -> Dict[str, str]:
    """Split cleaned text into logical project-document sections."""
    sections: Dict[str, List[str]] = {"preamble": []}
    current_section = "preamble"

    for line in cleaned_text.splitlines():
        if not line:
            sections[current_section].append("")
            continue

        # Candidate heading: short line, either uppercase, title-case, numbered, or ends with ':'
        is_short = len(line) <= 70
        matched = _classify_header(line) if is_short else None
        if matched:
            current_section = matched
            sections.setdefault(current_section, [])
            continue

        sections.setdefault(current_section, []).append(line)

    return {name: "\n".join(lines).strip() for name, lines in sections.items() if "\n".join(lines).strip()}


def tokenize_sentences(text: str) -> List[str]:
    """Sentence-tokenize text using NLTK punkt with a safe regex fallback."""
    if not text or not text.strip():
        return []
    try:
        return [s.strip() for s in nltk.sent_tokenize(text) if s.strip()]
    except LookupError:
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
