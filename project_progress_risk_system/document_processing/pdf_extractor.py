"""PDF text extraction using PyMuPDF with scanned-document detection and optional OCR."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import io

import pymupdf


@dataclass
class PDFExtractionResult:
    """Container for extracted PDF text, page metadata, and diagnostics."""

    raw_text: str
    pages: List[str] = field(default_factory=list)
    page_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    is_valid: bool = True
    is_empty: bool = False
    is_scanned_suspected: bool = False
    ocr_attempted: bool = False
    ocr_used: bool = False
    warnings: List[str] = field(default_factory=list)
    error_message: Optional[str] = None


def _try_ocr_page(page: pymupdf.Page) -> Optional[str]:
    """Attempt OCR on a single PyMuPDF page if pytesseract and Tesseract binary are available."""
    try:
        from PIL import Image
        import pytesseract
    except ImportError:
        return None

    try:
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img)
        return text or ""
    except Exception:
        return None


def extract_pdf_text(
    source: Union[str, Path, bytes],
    enable_ocr: bool = False,
) -> PDFExtractionResult:
    """Extract text and metadata from a PDF path or raw bytes.

    Handles corrupted files, empty files, and scanned PDFs gracefully.
    """
    if source is None or (isinstance(source, (bytes, bytearray)) and len(source) == 0):
        return PDFExtractionResult(
            raw_text="",
            is_valid=False,
            is_empty=True,
            error_message="Uploaded PDF file is empty.",
        )

    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists() or not path.is_file():
                return PDFExtractionResult(
                    raw_text="",
                    is_valid=False,
                    error_message=f"PDF file not found: {path}",
                )
            if path.stat().st_size == 0:
                return PDFExtractionResult(
                    raw_text="",
                    is_valid=False,
                    is_empty=True,
                    error_message="PDF file has zero bytes.",
                )
            doc = pymupdf.open(str(path))
        else:
            doc = pymupdf.open(stream=bytes(source), filetype="pdf")
    except Exception as exc:
        return PDFExtractionResult(
            raw_text="",
            is_valid=False,
            error_message=f"Unable to open PDF document: {exc}",
        )

    pages_text: List[str] = []
    warnings: List[str] = []
    image_pages = 0
    low_text_pages = 0
    ocr_attempted = False
    ocr_used = False

    try:
        page_count = len(doc)
        if page_count == 0:
            return PDFExtractionResult(
                raw_text="",
                page_count=0,
                is_valid=False,
                is_empty=True,
                error_message="PDF contains 0 pages.",
            )

        raw_meta = doc.metadata or {}
        metadata = {
            "title": (raw_meta.get("title") or "").strip(),
            "author": (raw_meta.get("author") or "").strip(),
            "subject": (raw_meta.get("subject") or "").strip(),
            "creator": (raw_meta.get("creator") or "").strip(),
        }

        for idx in range(page_count):
            page = doc[idx]
            text = page.get_text("text") or ""
            stripped_len = len("".join(text.split()))
            has_images = len(page.get_images(full=True)) > 0

            if has_images:
                image_pages += 1
            if stripped_len < 35:
                low_text_pages += 1

            if enable_ocr and stripped_len < 35 and has_images:
                ocr_attempted = True
                ocr_text = _try_ocr_page(page)
                if ocr_text and len(ocr_text.strip()) > stripped_len:
                    text = ocr_text
                    ocr_used = True

            pages_text.append(text)
    finally:
        doc.close()

    combined_text = "\n\n".join(pages_text).strip()
    is_empty = len(combined_text) == 0
    is_scanned_suspected = (
        (image_pages > 0 and low_text_pages >= max(1, page_count // 2))
        or (is_empty and image_pages > 0)
    )

    if is_scanned_suspected and not ocr_used:
        if ocr_attempted:
            warnings.append(
                "Document appears to be scanned, but local OCR (Tesseract) was unavailable or produced no text. "
                "Please enter missing project details manually or install Tesseract OCR."
            )
        else:
            warnings.append(
                "Document appears to be scanned (low selectable text with embedded images). "
                "Enable OCR processing or review and enter fields manually."
            )
    elif is_empty:
        warnings.append("No extractable text was found in this PDF document.")

    return PDFExtractionResult(
        raw_text=combined_text,
        pages=pages_text,
        page_count=page_count,
        metadata=metadata,
        is_valid=True,
        is_empty=is_empty,
        is_scanned_suspected=is_scanned_suspected,
        ocr_attempted=ocr_attempted,
        ocr_used=ocr_used,
        warnings=warnings,
    )
