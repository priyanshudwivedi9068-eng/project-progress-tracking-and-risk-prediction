"""Parametrized end-to-end tests across all 10 sample project PDFs (extraction + ML + risk)."""

import pytest

from document_processing.data_structuring import process_project_pdf
from ml.predict import predict_project_progress
from risk_analysis.risk_engine import analyze_project_risk
from utils.sample_data import SAMPLE_SPECS, ensure_sample_pdf_files


SAMPLE_PATHS = ensure_sample_pdf_files()


@pytest.mark.parametrize("spec", SAMPLE_SPECS, ids=[s["filename"] for s in SAMPLE_SPECS])
def test_sample_pdf_extraction_and_ml_pipeline(spec: dict) -> None:
    pdf_path = next(p for p in SAMPLE_PATHS if p.name == spec["filename"])
    doc_out = process_project_pdf(pdf_path)

    assert doc_out.pdf_result.is_valid is True
    assert doc_out.pdf_result.page_count >= 1
    assert doc_out.entities.overall_confidence >= 0.85
    assert doc_out.project_summary["total_tasks"] >= 5
    assert doc_out.project_summary["total_milestones"] >= 2
    assert doc_out.project_summary["budget"] is not None

    prog = predict_project_progress(doc_out.project_summary)
    risk = analyze_project_risk(doc_out.project_summary)

    assert prog["success"] is True
    assert 0.0 <= prog["estimated_progress"] <= 100.0
    assert risk["success"] is True
    assert risk["risk_category"] in ("Low", "Medium", "High")
    assert len(risk["contributing_factors"]) >= 3
    assert len(risk["recommendations"]) >= 1

    # Verify high-risk PDFs don't collapse to Low, and low-risk PDFs don't misclassify as High
    if spec["expected_risk"] == "High":
        assert risk["risk_category"] in ("Medium", "High")
        assert risk["overall_risk_score"] >= 50.0
    elif spec["expected_risk"] == "Low":
        assert risk["risk_category"] in ("Low", "Medium")
        assert risk["overall_risk_score"] < 50.0
