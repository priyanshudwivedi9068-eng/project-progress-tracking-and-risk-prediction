"""Document intelligence service bridging PDF extraction, size validation, review data, and DB persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from config import DATABASE_PATH, MAX_PDF_UPLOAD_BYTES
from document_processing.data_structuring import StructuredDocumentOutput, process_project_pdf
from document_processing.pdf_extractor import PDFExtractionResult
from services.project_service import save_new_project_with_items


def extract_document_for_review(
    source: Union[str, Path, bytes],
    enable_ocr: bool = False,
) -> StructuredDocumentOutput:
    """Validate PDF size limits and run the PDF intelligence pipeline."""
    if isinstance(source, (bytes, bytearray)) and len(source) > MAX_PDF_UPLOAD_BYTES:
        err = f"Uploaded PDF exceeds the maximum allowed size of {MAX_PDF_UPLOAD_BYTES // (1024 * 1024)} MB."
        return process_project_pdf(b"", enable_ocr=False) if False else _size_limit_error(err)
    if isinstance(source, (str, Path)) and Path(source).exists() and Path(source).stat().st_size > MAX_PDF_UPLOAD_BYTES:
        err = f"PDF file exceeds the maximum allowed size of {MAX_PDF_UPLOAD_BYTES // (1024 * 1024)} MB."
        return _size_limit_error(err)
    return process_project_pdf(source=source, enable_ocr=enable_ocr)


def _size_limit_error(message: str) -> StructuredDocumentOutput:
    import pandas as pd
    from document_processing.nlp_extractor import ExtractedProjectEntities

    pdf_res = PDFExtractionResult(raw_text="", is_valid=False, error_message=message, warnings=[message])
    return StructuredDocumentOutput(
        pdf_result=pdf_res,
        cleaned_text="",
        sections={},
        entities=ExtractedProjectEntities(warnings=[message]),
        project_summary={},
        tasks_df=pd.DataFrame(),
        milestones_df=pd.DataFrame(),
        warnings=[message],
    )


def save_reviewed_document_project(
    project_data: Dict[str, Any],
    tasks: List[Dict[str, Any]],
    milestones: List[Dict[str, Any]],
    file_name: str,
    file_size_bytes: int,
    page_count: int,
    is_scanned: bool,
    warnings: List[str],
    extraction_confidence: float = 1.0,
    uploaded_by: Optional[int] = None,
    db_path: Path = DATABASE_PATH,
) -> Tuple[bool, Dict[str, Any]]:
    """Persist user-validated project details, tasks, milestones, and document metadata."""
    doc_meta = {
        "file_name": Path(file_name).name,
        "file_size_bytes": file_size_bytes,
        "page_count": page_count,
        "is_scanned": is_scanned,
        "extraction_confidence": extraction_confidence,
        "uploaded_by": uploaded_by,
        "warnings": warnings,
    }
    return save_new_project_with_items(
        project_data=project_data,
        tasks=tasks,
        milestones=milestones,
        document_meta=doc_meta,
        db_path=db_path,
    )
