"""Document intelligence service bridging PDF extraction, review data, and DB persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

from config import DATABASE_PATH
from document_processing.data_structuring import StructuredDocumentOutput, process_project_pdf
from services.project_service import save_new_project_with_items


def extract_document_for_review(
    source: Union[str, Path, bytes],
    enable_ocr: bool = False,
) -> StructuredDocumentOutput:
    """Run the PDF intelligence pipeline and return structured output for user validation."""
    return process_project_pdf(source=source, enable_ocr=enable_ocr)


def save_reviewed_document_project(
    project_data: Dict[str, Any],
    tasks: List[Dict[str, Any]],
    milestones: List[Dict[str, Any]],
    file_name: str,
    file_size_bytes: int,
    page_count: int,
    is_scanned: bool,
    warnings: List[str],
    db_path: Path = DATABASE_PATH,
) -> Tuple[bool, Dict[str, Any]]:
    """Persist user-validated project details, tasks, milestones, and document metadata."""
    doc_meta = {
        "file_name": file_name,
        "file_size_bytes": file_size_bytes,
        "page_count": page_count,
        "is_scanned": is_scanned,
        "warnings": warnings,
    }
    return save_new_project_with_items(
        project_data=project_data,
        tasks=tasks,
        milestones=milestones,
        document_meta=doc_meta,
        db_path=db_path,
    )
