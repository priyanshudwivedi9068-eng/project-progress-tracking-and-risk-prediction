"""Document Intelligence API routes for secure PDF upload and structured extraction."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from backend.authentication.dependencies import require_roles
from config import MAX_PDF_UPLOAD_BYTES
from services.document_service import extract_document_for_review


router = APIRouter(prefix="/api/v1/documents", tags=["Document Intelligence"])


@router.post("/extract")
async def extract_pdf_endpoint(
    file: UploadFile = File(...),
    enable_ocr: bool = Form(default=False),
    _user=Depends(require_roles(["Admin", "Project Manager", "Analyst"])),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_PDF_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded PDF exceeds 15 MB size limit.")

    doc_out = extract_document_for_review(raw_bytes, enable_ocr=enable_ocr)
    if not doc_out.pdf_result.is_valid:
        raise HTTPException(status_code=422, detail=doc_out.pdf_result.error_message or "Invalid PDF file.")

    return {
        "file_name": file.filename,
        "page_count": doc_out.pdf_result.page_count,
        "is_scanned_suspected": doc_out.pdf_result.is_scanned_suspected,
        "ocr_used": doc_out.pdf_result.ocr_used,
        "extraction_confidence": doc_out.entities.overall_confidence,
        "field_confidence": doc_out.entities.field_confidence,
        "warnings": doc_out.warnings,
        "project_summary": doc_out.project_summary,
        "tasks": doc_out.tasks_df.to_dict(orient="records"),
        "milestones": doc_out.milestones_df.to_dict(orient="records"),
    }
