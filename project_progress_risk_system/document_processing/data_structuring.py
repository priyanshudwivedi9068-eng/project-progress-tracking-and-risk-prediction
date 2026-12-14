"""End-to-end document pipeline structuring extracted entities into DataFrames and project summaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from document_processing.nlp_extractor import ExtractedProjectEntities, extract_project_entities
from document_processing.pdf_extractor import PDFExtractionResult, extract_pdf_text
from document_processing.text_cleaner import clean_text, split_into_sections
from utils.helpers import compute_duration_days, parse_date_safe


TASK_COLUMNS = ["title", "description", "deadline", "status", "dependencies"]
MILESTONE_COLUMNS = ["title", "description", "deadline", "status"]


@dataclass
class StructuredDocumentOutput:
    """Complete output of the PDF intelligence pipeline ready for UI validation & DB persistence."""

    pdf_result: PDFExtractionResult
    cleaned_text: str
    sections: Dict[str, str]
    entities: ExtractedProjectEntities
    project_summary: Dict[str, Any]
    tasks_df: pd.DataFrame
    milestones_df: pd.DataFrame
    warnings: List[str] = field(default_factory=list)


def summarize_project_metrics(
    entities: ExtractedProjectEntities,
    tasks_df: pd.DataFrame,
    milestones_df: pd.DataFrame,
    reference_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Build structured project dictionary from extracted entities & DataFrames without fabricating missing fields."""
    ref_date = reference_date or date.today()

    total_tasks = int(len(tasks_df))
    completed_tasks = int((tasks_df["status"] == "Completed").sum()) if total_tasks else 0
    overdue_tasks = int((tasks_df["status"] == "Overdue").sum()) if total_tasks else 0
    pending_tasks = max(0, total_tasks - completed_tasks)

    total_milestones = int(len(milestones_df))
    completed_milestones = int((milestones_df["status"] == "Completed").sum()) if total_milestones else 0
    delayed_milestones = int((milestones_df["status"] == "Delayed").sum()) if total_milestones else 0

    planned_duration = compute_duration_days(entities.start_date, entities.deadline)
    start_parsed = parse_date_safe(entities.start_date)
    elapsed_duration: Optional[int] = None
    if start_parsed:
        elapsed_duration = max(1, (ref_date - start_parsed).days) if ref_date >= start_parsed else 0

    return {
        "name": entities.project_name or "",
        "description": entities.project_description or "",
        "project_manager": entities.project_manager or "",
        "project_type": entities.project_type or "Software Development",
        "project_complexity": entities.project_complexity or "Medium",
        "start_date": entities.start_date,
        "deadline": entities.deadline,
        "planned_duration": planned_duration,
        "elapsed_duration": elapsed_duration,
        "budget": entities.budget,
        "budget_spent": entities.budget_spent,
        "resource_info": entities.resource_info or "",
        "resource_utilization": entities.resource_utilization,
        "reported_completion_pct": entities.reported_completion_pct,
        "extraction_confidence": entities.overall_confidence,
        "field_confidence": entities.field_confidence,
        "total_tasks": total_tasks,
        "completed_tasks": completed_tasks,
        "pending_tasks": pending_tasks,
        "overdue_tasks": overdue_tasks,
        "total_milestones": total_milestones,
        "completed_milestones": completed_milestones,
        "delayed_milestones": delayed_milestones,
    }


def process_project_pdf(
    source: Union[str, Path, bytes],
    enable_ocr: bool = False,
    reference_date: Optional[date] = None,
) -> StructuredDocumentOutput:
    """Run full pipeline: PDF Upload -> Text Extraction -> Cleaning -> NLP -> Structured Data."""
    pdf_result = extract_pdf_text(source, enable_ocr=enable_ocr)
    cleaned = clean_text(pdf_result.raw_text) if pdf_result.is_valid else ""
    sections = split_into_sections(cleaned) if cleaned else {}
    entities = extract_project_entities(cleaned, sections, pdf_metadata=pdf_result.metadata)

    tasks_df = pd.DataFrame(entities.tasks, columns=TASK_COLUMNS) if entities.tasks else pd.DataFrame(columns=TASK_COLUMNS)
    milestones_df = (
        pd.DataFrame(entities.milestones, columns=MILESTONE_COLUMNS)
        if entities.milestones
        else pd.DataFrame(columns=MILESTONE_COLUMNS)
    )

    summary = summarize_project_metrics(entities, tasks_df, milestones_df, reference_date=reference_date)

    combined_warnings = list(dict.fromkeys([*pdf_result.warnings, *entities.warnings]))
    if pdf_result.error_message:
        combined_warnings.insert(0, pdf_result.error_message)

    return StructuredDocumentOutput(
        pdf_result=pdf_result,
        cleaned_text=cleaned,
        sections=sections,
        entities=entities,
        project_summary=summary,
        tasks_df=tasks_df,
        milestones_df=milestones_df,
        warnings=combined_warnings,
    )
