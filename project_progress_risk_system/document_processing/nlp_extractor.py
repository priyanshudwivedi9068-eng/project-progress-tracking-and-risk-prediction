"""NLP-based entity, task, milestone, date, and budget extraction for project PDFs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import nltk

from config import COMPLEXITY_LEVELS, PROJECT_TYPES
from document_processing.text_cleaner import tokenize_sentences
from utils.helpers import parse_date_safe


DATE_PATTERN = re.compile(
    r"\b("
    r"\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2},?\s+\d{4}"
    r"|\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{4}"
    r")\b",
    flags=re.IGNORECASE,
)

MONEY_PATTERN = re.compile(
    r"(?:USD|US\$|\$|EUR|€|GBP|£|INR|₹)\s*([\d,]+(?:\.\d+)?)\s*([kKmMbB])?\b"
    r"|\b([\d,]+(?:\.\d+)?)\s*([kKmM])?\s*(?:USD|dollars)\b",
    flags=re.IGNORECASE,
)


@dataclass
class ExtractedProjectEntities:
    """Structured entities extracted from a project PDF before DataFrame conversion."""

    project_name: Optional[str] = None
    project_description: Optional[str] = None
    project_manager: Optional[str] = None
    project_type: Optional[str] = None
    project_complexity: Optional[str] = None
    start_date: Optional[str] = None
    deadline: Optional[str] = None
    budget: Optional[float] = None
    budget_spent: Optional[float] = None
    resource_info: Optional[str] = None
    resource_utilization: Optional[float] = None
    reported_completion_pct: Optional[float] = None
    project_status_label: Optional[str] = None
    tasks: List[Dict[str, Any]] = field(default_factory=list)
    milestones: List[Dict[str, Any]] = field(default_factory=list)
    dates_found: List[str] = field(default_factory=list)
    monetary_values_found: List[float] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    confidence_notes: Dict[str, str] = field(default_factory=dict)
    field_confidence: Dict[str, float] = field(default_factory=dict)
    overall_confidence: float = 0.0


def _parse_money_match(match: re.Match[str]) -> Optional[float]:
    raw_num = match.group(1) or match.group(3)
    suffix = (match.group(2) or match.group(4) or "").lower()
    if not raw_num:
        return None
    try:
        val = float(raw_num.replace(",", ""))
    except ValueError:
        return None
    if suffix == "k":
        val *= 1_000.0
    elif suffix == "m":
        val *= 1_000_000.0
    elif suffix == "b":
        val *= 1_000_000_000.0
    return round(val, 2)


def extract_monetary_values(text: str) -> List[float]:
    """Extract all monetary amounts from text."""
    values: List[float] = []
    for match in MONEY_PATTERN.finditer(text or ""):
        parsed = _parse_money_match(match)
        if parsed is not None and parsed > 0:
            values.append(parsed)
    return values


def extract_dates(text: str) -> List[str]:
    """Extract and ISO-normalize date strings found in text."""
    found: List[str] = []
    for match in DATE_PATTERN.finditer(text or ""):
        parsed = parse_date_safe(match.group(1))
        if parsed:
            iso = parsed.isoformat()
            if iso not in found:
                found.append(iso)
    return found


def normalize_task_status(raw_status: Optional[str]) -> str:
    """Normalize arbitrary task status wording to canonical task status labels."""
    if not raw_status:
        return "Not Started"
    s = raw_status.strip().lower()
    if any(k in s for k in ("complete", "done", "finish", "closed", "resolved", "100%")):
        return "Completed"
    if any(k in s for k in ("overdue", "past due", "late", "missed", "delayed")):
        return "Overdue"
    if any(k in s for k in ("block", "stalled", "on hold", "impeded")):
        return "Blocked"
    if any(k in s for k in ("not started", "not-started", "pending", "todo", "to do", "planned", "open")):
        return "Not Started"
    if any(k in s for k in ("in progress", "in-progress", "active", "ongoing", "wip", "started", "working")):
        return "In Progress"
    return "Not Started"


def normalize_milestone_status(raw_status: Optional[str]) -> str:
    """Normalize milestone status labels."""
    if not raw_status:
        return "Pending"
    s = raw_status.strip().lower()
    if any(k in s for k in ("complete", "achieved", "met", "done", "signed off", "100%")):
        return "Completed"
    if any(k in s for k in ("delay", "overdue", "missed", "late", "slipped", "at risk")):
        return "Delayed"
    if any(k in s for k in ("in progress", "in-progress", "active", "ongoing")):
        return "In Progress"
    return "Pending"


def _extract_labeled_field(text: str, labels: List[str]) -> Optional[str]:
    for label in labels:
        pattern = re.compile(
            rf"(?:^|\n)\s*(?:[-*]\s*)?{re.escape(label)}\s*[:\-]\s*(.+)",
            flags=re.IGNORECASE,
        )
        m = pattern.search(text)
        if m:
            val = m.group(1).strip()
            if val:
                return val
    return None


def _infer_project_type(text: str) -> Optional[str]:
    lower = text.lower()
    keyword_map = {
        "Data & AI Platform": ["machine learning", "ai ", "data platform", "analytics", "nlp", "llm", "data pipeline"],
        "Infrastructure & Cloud": ["cloud", "kubernetes", "aws", "azure", "gcp", "infrastructure", "migration", "devops"],
        "Enterprise ERP": ["erp", "sap", "oracle", "crm", "enterprise resource", "supply chain"],
        "Mobile Application": ["mobile app", "ios", "android", "react native", "flutter"],
        "Cybersecurity": ["cybersecurity", "security", "zero trust", "soc", "iam", "compliance audit"],
        "Software Development": ["software", "web application", "api", "microservices", "portal", "backend", "frontend"],
    }
    for ptype in PROJECT_TYPES:
        if ptype.lower() in lower:
            return ptype
    for ptype, keywords in keyword_map.items():
        if any(kw in lower for kw in keywords):
            return ptype
    return None


def _infer_complexity(text: str) -> Optional[str]:
    labeled = _extract_labeled_field(text, ["Project Complexity", "Complexity", "Complexity Level"])
    if labeled:
        for lvl in COMPLEXITY_LEVELS:
            if lvl.lower() in labeled.lower():
                return lvl
    lower = text.lower()
    if "critical complexity" in lower or "mission-critical" in lower:
        return "Critical"
    if "high complexity" in lower or "highly complex" in lower:
        return "High"
    if "medium complexity" in lower or "moderate complexity" in lower:
        return "Medium"
    if "low complexity" in lower:
        return "Low"
    return None


def _extract_status_from_line(line: str) -> Optional[str]:
    # Check bracketed/parenthesized status or explicit "Status: ..."
    m = re.search(r"status\s*[:=]\s*([A-Za-z \-]+)", line, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(
        r"[\[(]\s*(completed|done|in progress|in-progress|overdue|delayed|blocked|pending|not started)\s*[\])]",
        line,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    m = re.search(
        r"\b(completed|overdue|delayed|blocked|in progress|in-progress|not started|pending)\b\s*$",
        line.strip(),
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    return None


def _is_task_like_sentence(sentence: str) -> bool:
    """Use NLTK POS tagging / action heuristics to detect task-related sentences."""
    if len(sentence) < 12 or len(sentence) > 220:
        return False
    lower = sentence.lower()
    if any(k in lower for k in ("task", "deliverable", "action item", "implement", "build", "deploy", "configure", "test", "migrate", "design", "integrate", "review")):
        try:
            tokens = nltk.word_tokenize(sentence)
            tagged = nltk.pos_tag(tokens)
            return any(tag.startswith("VB") for _, tag in tagged)
        except LookupError:
            return True
    return False


def _parse_items_from_block(block_text: str, is_milestone: bool = False) -> List[Dict[str, Any]]:
    """Parse task or milestone entries from structured lines, pipe tables, or bullets."""
    items: List[Dict[str, Any]] = []
    seen_titles = set()

    for raw_line in block_text.splitlines():
        line = raw_line.strip()
        if not line or len(line) < 4:
            continue
        # Skip table header rows
        if re.match(r"^(?:id|task|milestone|#|no\.?)\s*[|\t,]", line, flags=re.IGNORECASE) and "status" in line.lower():
            continue
        if set(line) <= set("-_=| "):
            continue

        # Pipe-delimited or multi-space table row: e.g., "T1 | API Setup | 2026-04-10 | Completed"
        parts = [p.strip() for p in re.split(r"\s*\|\s*|\t+", line) if p.strip()]
        if len(parts) >= 2:
            # Drop leading ID token like T-01 or M1 or 1.
            if re.fullmatch(r"(?:[TM]-?\d+|\d+\.?)", parts[0], flags=re.IGNORECASE) and len(parts) >= 3:
                parts = parts[1:]
            title = parts[0][:140]
            rest = " ".join(parts[1:])
            dates = extract_dates(rest)
            raw_stat = _extract_status_from_line(rest) or parts[-1]
            status = normalize_milestone_status(raw_stat) if is_milestone else normalize_task_status(raw_stat)
            desc = parts[1] if len(parts) >= 3 and not extract_dates(parts[1]) else title
        else:
            # Bullet or numbered or prefixed line: "- Build Auth API (Due: 2026-05-01) [Completed]"
            cleaned = re.sub(r"^(?:[-*]|\d+[.)]|(?:task|milestone)\s*[A-Z0-9\-]*\s*[:\-])\s*", "", line, flags=re.IGNORECASE).strip()
            if not cleaned:
                continue
            dates = extract_dates(cleaned)
            raw_stat = _extract_status_from_line(cleaned)
            # Strip trailing metadata tags from title
            title_candidate = re.sub(r"[\[(].*?[\])]", "", cleaned)
            title_candidate = DATE_PATTERN.sub("", title_candidate)
            title_candidate = re.sub(r"(?:due|deadline|target|status)\s*[:\-].*$", "", title_candidate, flags=re.IGNORECASE)
            title = re.sub(r"\s*[-–|:,]+\s*$", "", title_candidate).strip()[:140]
            if len(title) < 3:
                title = cleaned[:140]
            status = normalize_milestone_status(raw_stat) if is_milestone else normalize_task_status(raw_stat)
            desc = cleaned

        key = title.lower()
        if key in seen_titles:
            continue
        seen_titles.add(key)

        dep_match = re.search(
            r"(?:depends\s+on|blocked\s+by|after|dependencies?)\s*[:\-]\s*([A-Za-z0-9\-_,\s]+)",
            desc,
            flags=re.IGNORECASE,
        )
        dependencies = (
            [d.strip() for d in dep_match.group(1).split(",") if d.strip()][:5]
            if dep_match
            else []
        )

        items.append(
            {
                "title": title,
                "description": desc,
                "deadline": dates[-1] if dates else None,
                "status": status,
                "dependencies": dependencies,
            }
        )
    return items


def extract_project_entities(
    cleaned_text: str,
    sections: Dict[str, str],
    pdf_metadata: Optional[Dict[str, Any]] = None,
) -> ExtractedProjectEntities:
    """Extract structured project attributes, tasks, and milestones using NLP & pattern matching."""
    result = ExtractedProjectEntities()
    pdf_metadata = pdf_metadata or {}

    if not cleaned_text or not cleaned_text.strip():
        result.warnings.append("Document contains no readable text to extract.")
        return result

    result.dates_found = extract_dates(cleaned_text)
    result.monetary_values_found = extract_monetary_values(cleaned_text)

    # 1. Project Name
    name = _extract_labeled_field(
        cleaned_text,
        ["Project Name", "Project Title", "Initiative Name", "Project"],
    )
    if not name and pdf_metadata.get("title"):
        name = pdf_metadata["title"]
    if not name:
        # Fallback: first non-generic line in preamble
        for line in cleaned_text.splitlines()[:8]:
            stripped = line.strip()
            if 4 <= len(stripped) <= 95 and not re.match(r"^(?:confidential|draft|page|date|prepared)", stripped, re.I):
                name = stripped
                result.confidence_notes["project_name"] = "Inferred from document header line"
                break
    result.project_name = name

    # 2. Description
    desc = _extract_labeled_field(cleaned_text, ["Project Description", "Description", "Summary", "Scope"])
    if not desc and "overview" in sections:
        sents = tokenize_sentences(sections["overview"])
        desc = " ".join(sents[:3]) if sents else sections["overview"][:400]
    elif not desc and "preamble" in sections:
        sents = tokenize_sentences(sections["preamble"])
        long_sents = [s for s in sents if len(s) > 40 and ":" not in s[:22]]
        if long_sents:
            desc = " ".join(long_sents[:2])
    result.project_description = desc.strip() if desc else None

    # 3. Project Manager
    pm = _extract_labeled_field(
        cleaned_text,
        ["Project Manager", "PM", "Project Lead", "Program Manager", "Owner", "Managed By"],
    )
    if not pm and pdf_metadata.get("author"):
        pm = pdf_metadata["author"]
        result.confidence_notes["project_manager"] = "Inferred from PDF author metadata"
    result.project_manager = pm

    # 4. Type & Complexity
    result.project_type = _infer_project_type(cleaned_text)
    result.project_complexity = _infer_complexity(cleaned_text)

    # 5. Start Date & Deadline
    start_raw = _extract_labeled_field(
        cleaned_text,
        ["Project Start Date", "Start Date", "Kickoff Date", "Commencement Date", "Start"],
    )
    deadline_raw = _extract_labeled_field(
        cleaned_text,
        ["Project Deadline", "Deadline", "Target Completion", "Target End Date", "End Date", "Due Date", "Completion Date"],
    )
    if start_raw:
        dates = extract_dates(start_raw)
        result.start_date = dates[0] if dates else None
    if deadline_raw:
        dates = extract_dates(deadline_raw)
        result.deadline = dates[0] if dates else None

    # 6. Budget & Spent
    budget_raw = _extract_labeled_field(
        cleaned_text,
        ["Total Budget", "Project Budget", "Approved Budget", "Budget Allocation", "Budget"],
    )
    spent_raw = _extract_labeled_field(
        cleaned_text,
        ["Budget Spent", "Actual Spend", "Spent to Date", "Expenditure", "Actual Cost", "Spent"],
    )
    if budget_raw:
        vals = extract_monetary_values(budget_raw)
        if vals:
            result.budget = vals[0]
    elif "budget" in sections:
        vals = extract_monetary_values(sections["budget"])
        if vals:
            result.budget = max(vals)
            result.confidence_notes["budget"] = "Inferred largest monetary value in Budget section"

    if spent_raw:
        vals = extract_monetary_values(spent_raw)
        if vals:
            result.budget_spent = vals[0]

    # 7. Resource Information, Reported Completion %, & Project Status
    res_raw = _extract_labeled_field(
        cleaned_text,
        ["Resource Utilization", "Team Utilization", "Allocation"],
    )
    if res_raw:
        pct_m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", res_raw)
        if pct_m:
            result.resource_utilization = round(float(pct_m.group(1)) / 100.0, 3)
    if "resources" in sections:
        result.resource_info = sections["resources"][:350]
        if result.resource_utilization is None:
            pct_m = re.search(r"utilization\s*(?:is|at|:)?\s*(\d{1,3}(?:\.\d+)?)\s*%", sections["resources"], re.I)
            if pct_m:
                result.resource_utilization = round(float(pct_m.group(1)) / 100.0, 3)

    comp_raw = _extract_labeled_field(
        cleaned_text,
        ["Completion Percentage", "Overall Progress", "Completion", "Progress"],
    )
    if comp_raw:
        pct_m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", comp_raw)
        if pct_m:
            result.reported_completion_pct = round(min(100.0, max(0.0, float(pct_m.group(1)))), 2)

    result.project_status_label = _extract_labeled_field(
        cleaned_text,
        ["Project Status", "Overall Status", "Current Status", "Status"],
    )

    # 8. Tasks Extraction
    if "tasks" in sections:
        result.tasks = _parse_items_from_block(sections["tasks"], is_milestone=False)

    # Fallback: scan lines/sentences outside tasks section if tasks empty
    if not result.tasks:
        candidate_lines = [
            ln for ln in cleaned_text.splitlines()
            if re.match(r"^(?:[-*]|\d+[.)]|task\s+\d+|T-\d+)", ln.strip(), flags=re.IGNORECASE)
            and "milestone" not in ln.lower()
        ]
        if candidate_lines:
            result.tasks = _parse_items_from_block("\n".join(candidate_lines), is_milestone=False)
        else:
            # Sentence-level NLP fallback
            for sent in tokenize_sentences(cleaned_text):
                if _is_task_like_sentence(sent) and "milestone" not in sent.lower():
                    dates = extract_dates(sent)
                    stat = normalize_task_status(_extract_status_from_line(sent))
                    result.tasks.append(
                        {
                            "title": sent[:110],
                            "description": sent,
                            "deadline": dates[-1] if dates else None,
                            "status": stat,
                        }
                    )
                    if len(result.tasks) >= 15:
                        break
            if result.tasks:
                result.confidence_notes["tasks"] = "Extracted from action-oriented sentences"

    # 9. Milestones Extraction
    if "milestones" in sections:
        result.milestones = _parse_items_from_block(sections["milestones"], is_milestone=True)
    if not result.milestones:
        ms_lines = [
            ln for ln in cleaned_text.splitlines()
            if re.search(r"\b(?:milestone|M\d+|phase gate|go-live)\b", ln, flags=re.IGNORECASE)
            and len(ln.strip()) > 10
        ]
        if ms_lines:
            result.milestones = _parse_items_from_block("\n".join(ms_lines), is_milestone=True)

    # 10. Honest missing-field warnings (never silently fabricate)
    if not result.project_name:
        result.warnings.append("Project name could not be reliably identified.")
    if not result.start_date:
        result.warnings.append("Project start date was not found in the document.")
    if not result.deadline:
        result.warnings.append("Project deadline was not found in the document.")
    if result.budget is None:
        result.warnings.append("Total project budget was not found in the document.")
    if not result.tasks:
        result.warnings.append("No tasks were extracted from the document. Please add tasks manually.")
    if not result.milestones:
        result.warnings.append("No milestones were extracted from the document.")

    # 11. Per-field Confidence Scoring (0.0 - 1.0)
    fc: Dict[str, float] = {}
    fc["project_name"] = 0.95 if (result.project_name and "project_name" not in result.confidence_notes) else (0.60 if result.project_name else 0.0)
    fc["project_manager"] = 0.90 if (result.project_manager and "project_manager" not in result.confidence_notes) else (0.55 if result.project_manager else 0.0)
    fc["start_date"] = 0.95 if result.start_date else 0.0
    fc["deadline"] = 0.95 if result.deadline else 0.0
    fc["budget"] = 0.95 if (result.budget is not None and "budget" not in result.confidence_notes) else (0.65 if result.budget is not None else 0.0)
    fc["tasks"] = 0.92 if (result.tasks and "tasks" not in result.confidence_notes) else (0.60 if result.tasks else 0.0)
    fc["milestones"] = 0.90 if result.milestones else 0.0
    fc["resource_utilization"] = 0.90 if result.resource_utilization is not None else 0.0
    result.field_confidence = fc
    result.overall_confidence = round(sum(fc.values()) / max(len(fc), 1), 2)

    return result
