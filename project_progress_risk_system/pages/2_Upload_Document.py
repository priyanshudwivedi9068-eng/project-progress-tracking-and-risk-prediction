"""Page 2: PDF Document Upload, NLP Extraction Preview, Validation, and Project Creation."""

from __future__ import annotations

from datetime import date
import pandas as pd
import streamlit as st

from config import COMPLEXITY_LEVELS, MILESTONE_STATUSES, PROJECT_TYPES, TASK_STATUSES
from services.document_service import extract_document_for_review, save_reviewed_document_project
from utils.helpers import parse_date_safe
from utils.sample_data import ensure_sample_pdf_files
from utils.ui_theme import apply_page_theme


st.set_page_config(page_title="Upload Project Document", page_icon="📄", layout="wide")
apply_page_theme(
    "Upload Project Document",
    "Extract project metadata, tasks, milestones, budgets, and deadlines from PDF reports with human-in-the-loop validation.",
)

# Provide all 10 sample PDFs for download & quick testing
sample_paths = ensure_sample_pdf_files()
with st.expander(f"Sample Test PDFs ({len(sample_paths)} realistic project reports ready to download & test)"):
    cols = st.columns(2)
    for idx, spath in enumerate(sample_paths):
        with cols[idx % 2]:
            st.download_button(
                label=f"Download {spath.name}",
                data=spath.read_bytes(),
                file_name=spath.name,
                mime="application/pdf",
                key=f"dl_sample_{idx}",
            )

up_col1, up_col2 = st.columns([3, 1])
with up_col1:
    uploaded_file = st.file_uploader("Upload Project PDF (Proposal, Plan, Schedule, Budget, or Status Report)", type=["pdf"])
with up_col2:
    enable_ocr = st.checkbox("Enable OCR fallback", value=False, help="Attempt OCR if the uploaded PDF is scanned.")

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_sig = f"{uploaded_file.name}:{len(file_bytes)}:{enable_ocr}"

    if st.session_state.get("extracted_file_sig") != file_sig:
        with st.spinner("Running PyMuPDF extraction and NLP entity parsing..."):
            doc_out = extract_document_for_review(file_bytes, enable_ocr=enable_ocr)
        st.session_state["extracted_file_sig"] = file_sig
        st.session_state["doc_out"] = doc_out
        st.session_state["uploaded_file_name"] = uploaded_file.name
        st.session_state["uploaded_file_size"] = len(file_bytes)

doc_out = st.session_state.get("doc_out")

if doc_out is None:
    st.info("Upload a PDF file above to start extraction, or inspect a sample document.")
    st.stop()

if not doc_out.pdf_result.is_valid:
    st.error(doc_out.pdf_result.error_message or "Invalid PDF file.")
    st.stop()

if doc_out.warnings:
    st.warning("**Extraction Warnings (please review & complete missing fields):**\n\n" + "\n".join(f"- {w}" for w in doc_out.warnings))

# Confidence meter & per-field extraction quality
overall_conf = float(getattr(doc_out.entities, "overall_confidence", 0.0))
fc = getattr(doc_out.entities, "field_confidence", {})
c_conf1, c_conf2 = st.columns([1, 2.5])
with c_conf1:
    st.metric("Overall Extraction Confidence", f"{overall_conf * 100:.0f}%")
with c_conf2:
    if fc:
        conf_df = pd.DataFrame(
            [{"Field": k.replace("_", " ").title(), "Confidence": f"{v * 100:.0f}%"} for k, v in fc.items()]
        )
        st.dataframe(conf_df.T, width="stretch")

with st.expander("Document Preview & Detected Sections", expanded=False):
    st.caption(
        f"Pages: {doc_out.pdf_result.page_count} | Scanned suspected: {doc_out.pdf_result.is_scanned_suspected} | "
        f"OCR used: {doc_out.pdf_result.ocr_used}"
    )
    st.text_area("Cleaned Extracted Text", value=doc_out.cleaned_text[:6000], height=220, disabled=True)
    if doc_out.sections:
        st.write("Detected Sections:", list(doc_out.sections.keys()))

st.markdown('<div class="pm-section-title">Review & Edit Extracted Project Information</div>', unsafe_allow_html=True)
summary = doc_out.project_summary

with st.form("validate_extracted_project_form"):
    c1, c2 = st.columns(2)
    with c1:
        name = st.text_input("Project Name *", value=summary.get("name", ""))
        manager = st.text_input("Project Manager", value=summary.get("project_manager", ""))
        ptype_idx = PROJECT_TYPES.index(summary["project_type"]) if summary.get("project_type") in PROJECT_TYPES else 0
        project_type = st.selectbox("Project Type", options=PROJECT_TYPES, index=ptype_idx)
        comp_idx = (
            COMPLEXITY_LEVELS.index(summary["project_complexity"])
            if summary.get("project_complexity") in COMPLEXITY_LEVELS
            else 1
        )
        project_complexity = st.selectbox("Project Complexity", options=COMPLEXITY_LEVELS, index=comp_idx)

    with c2:
        default_start = parse_date_safe(summary.get("start_date")) or date.today()
        default_deadline = parse_date_safe(summary.get("deadline")) or date.today()
        start_date_val = st.date_input("Start Date *", value=default_start)
        deadline_val = st.date_input("Project Deadline *", value=default_deadline)
        budget_val = st.number_input(
            "Total Budget ($)*",
            min_value=0.0,
            value=float(summary["budget"]) if summary.get("budget") is not None else 0.0,
            step=1000.0,
        )
        spent_val = st.number_input(
            "Budget Spent ($)",
            min_value=0.0,
            value=float(summary["budget_spent"]) if summary.get("budget_spent") is not None else 0.0,
            step=1000.0,
        )

    description = st.text_area("Project Description", value=summary.get("description", ""), height=90)
    res_util_pct = st.slider(
        "Resource Utilization (%)",
        min_value=20,
        max_value=130,
        value=int(round(float(summary["resource_utilization"]) * 100)) if summary.get("resource_utilization") else 78,
    )

    st.markdown("**Extracted Tasks (add, edit, or delete rows before saving)**")
    tasks_init = doc_out.tasks_df.copy()
    if tasks_init.empty:
        tasks_init = pd.DataFrame([{"title": "", "description": "", "deadline": "", "status": "Not Started", "dependencies": []}])
    if "dependencies" in tasks_init.columns:
        tasks_init["dependencies"] = tasks_init["dependencies"].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x or ""))
    else:
        tasks_init["dependencies"] = ""
    edited_tasks_df = st.data_editor(
        tasks_init,
        num_rows="dynamic",
        width="stretch",
        column_config={
            "title": st.column_config.TextColumn("Task Title", required=True),
            "description": st.column_config.TextColumn("Description"),
            "deadline": st.column_config.TextColumn("Deadline (YYYY-MM-DD)"),
            "status": st.column_config.SelectboxColumn("Status", options=TASK_STATUSES, default="Not Started"),
            "dependencies": st.column_config.TextColumn("Dependencies"),
        },
        key="upload_tasks_editor",
    )

    st.markdown("**Extracted Milestones**")
    ms_init = doc_out.milestones_df.copy()
    if ms_init.empty:
        ms_init = pd.DataFrame([{"title": "", "description": "", "deadline": "", "status": "Pending"}])
    edited_ms_df = st.data_editor(
        ms_init,
        num_rows="dynamic",
        width="stretch",
        column_config={
            "title": st.column_config.TextColumn("Milestone Title", required=True),
            "description": st.column_config.TextColumn("Description"),
            "deadline": st.column_config.TextColumn("Deadline (YYYY-MM-DD)"),
            "status": st.column_config.SelectboxColumn("Status", options=MILESTONE_STATUSES, default="Pending"),
        },
        key="upload_ms_editor",
    )

    submitted = st.form_submit_button("Validate, Save Project & Run ML Predictions", type="primary")

if submitted:
    clean_tasks = [
        row for row in edited_tasks_df.fillna("").to_dict(orient="records") if str(row.get("title", "")).strip()
    ]
    clean_milestones = [
        row for row in edited_ms_df.fillna("").to_dict(orient="records") if str(row.get("title", "")).strip()
    ]

    elapsed_days = max(1, (date.today() - start_date_val).days) if date.today() >= start_date_val else 0
    project_payload = {
        "name": name.strip(),
        "description": description.strip(),
        "project_manager": manager.strip(),
        "project_type": project_type,
        "project_complexity": project_complexity,
        "start_date": start_date_val.isoformat(),
        "deadline": deadline_val.isoformat(),
        "elapsed_duration": elapsed_days,
        "budget": budget_val,
        "budget_spent": spent_val,
        "resource_info": summary.get("resource_info", ""),
        "resource_utilization": round(res_util_pct / 100.0, 3),
    }

    if not clean_tasks:
        st.error("Please keep or enter at least 1 task so the ML models can evaluate project progress and risk.")
    else:
        ok, result = save_reviewed_document_project(
            project_data=project_payload,
            tasks=clean_tasks,
            milestones=clean_milestones,
            file_name=st.session_state.get("uploaded_file_name", "uploaded.pdf"),
            file_size_bytes=int(st.session_state.get("uploaded_file_size", 0)),
            page_count=doc_out.pdf_result.page_count,
            is_scanned=doc_out.pdf_result.is_scanned_suspected,
            warnings=doc_out.warnings,
            extraction_confidence=overall_conf,
        )
        if not ok:
            for err in result.get("errors", []):
                st.error(err)
        else:
            analysis = result["analysis"]
            if not analysis.get("success"):
                st.warning(
                    f"Project saved (ID #{result['project_id']}), but ML prediction reported: {analysis.get('error')}"
                )
                for issue in analysis.get("validation_issues", []):
                    st.caption(f"- {issue}")
            else:
                prog = analysis["progress"]
                risk = analysis["risk"]
                st.success(
                    f"Project **{name}** saved (ID #{result['project_id']})! "
                    f"ML-Estimated Progress: **{prog['estimated_progress']:.1f}%** "
                    f"(Actual task completion: {prog['actual_progress']:.1f}%) | "
                    f"Delay Risk: **{risk['risk_category']}** ({risk['delay_probability']*100:.1f}%)."
                )
