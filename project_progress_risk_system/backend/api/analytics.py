"""Predictions, Risk Analysis, Historical Trends, Scenario Simulation, Reports, and MLOps API routes."""

from __future__ import annotations

import json
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response

from backend.authentication.dependencies import authorize_project_access, get_current_user, require_roles
from backend.schemas.api_models import ScenarioSimulationRequest, SnapshotCreateRequest
from config import PROGRESS_METRICS_PATH, RISK_METRICS_PATH, SIP_METRICS_PATH
from database import db
from ml.monitoring.drift import evaluate_data_drift, get_model_registry
from reporting.pdf_report import generate_project_pdf_report
from scenario_simulation.simulator import run_what_if_simulation
from services.historical_service import compute_historical_analytics, record_snapshot_from_current_state
from services.prediction_service import run_and_persist_project_analysis
from services.project_service import get_project_full_detail


router = APIRouter(prefix="/api/v1", tags=["Analytics, Simulation & MLOps"])


@router.post("/projects/{project_id}/predict")
def predict_project(project_id: int, current_user=Depends(get_current_user)):
    proj = db.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    authorize_project_access(proj, current_user, write=False)

    res = run_and_persist_project_analysis(project_id)
    if not res.get("success"):
        raise HTTPException(status_code=422, detail=res.get("error", "Prediction failed."))
    return res


@router.get("/projects/{project_id}/risk")
def get_project_risk(project_id: int, current_user=Depends(get_current_user)):
    detail = get_project_full_detail(project_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Project not found.")
    authorize_project_access(detail["project"], current_user, write=False)

    if not detail["risk_analysis"]:
        res = run_and_persist_project_analysis(project_id)
        if not res.get("success"):
            raise HTTPException(status_code=422, detail=res.get("error"))
        return res["risk"]
    return detail["risk_analysis"]


@router.get("/projects/{project_id}/history")
def get_project_history(project_id: int, current_user=Depends(get_current_user)):
    proj = db.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    authorize_project_access(proj, current_user, write=False)
    return compute_historical_analytics(project_id)


@router.post("/projects/{project_id}/snapshots")
def create_project_snapshot(
    project_id: int,
    payload: SnapshotCreateRequest,
    current_user=Depends(require_roles(["Admin", "Project Manager"])),
):
    proj = db.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found.")
    authorize_project_access(proj, current_user, write=True)

    run_and_persist_project_analysis(project_id)
    snap_id = record_snapshot_from_current_state(
        project_id=project_id,
        snapshot_date=payload.snapshot_date,
        week_label=payload.week_label,
        notes=payload.notes,
    )
    return {"snapshot_id": snap_id, "history": compute_historical_analytics(project_id)}


@router.post("/projects/{project_id}/simulate")
def simulate_project_scenario(
    project_id: int,
    payload: ScenarioSimulationRequest,
    current_user=Depends(get_current_user),
):
    detail = get_project_full_detail(project_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Project not found.")
    authorize_project_access(detail["project"], current_user, write=False)

    sim = run_what_if_simulation(
        base_project_input=detail["live_metrics"],
        extend_deadline_days=payload.extend_deadline_days,
        new_resource_utilization=payload.new_resource_utilization,
        budget_adjustment=payload.budget_adjustment,
        complete_overdue_tasks=payload.complete_overdue_tasks,
        complete_delayed_milestones=payload.complete_delayed_milestones,
    )
    if not sim.get("success"):
        raise HTTPException(status_code=422, detail=sim.get("error", "Simulation failed."))
    return sim


@router.get("/projects/{project_id}/report/pdf")
def download_project_report_pdf(project_id: int, current_user=Depends(get_current_user)):
    detail = get_project_full_detail(project_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Project not found.")
    authorize_project_access(detail["project"], current_user, write=False)

    history = compute_historical_analytics(project_id)
    pdf_bytes = generate_project_pdf_report(detail, historical_analytics=history)
    safe_name = f"project_{project_id}_report.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


@router.get("/mlops/metrics")
def get_mlops_metrics(_user=Depends(get_current_user)):
    def _read(p):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    return {
        "progress_metrics": _read(PROGRESS_METRICS_PATH),
        "risk_metrics": _read(RISK_METRICS_PATH),
        "sip_metrics": _read(SIP_METRICS_PATH),
    }


@router.get("/mlops/registry")
def get_mlops_registry(_user=Depends(get_current_user)):
    return {"registry": get_model_registry()}


@router.get("/mlops/drift")
def get_mlops_drift(_user=Depends(get_current_user)):
    preds = db.list_all_predictions(limit=500)
    rows = []
    for p in preds:
        try:
            payload = json.loads(p.get("feature_payload_json") or "{}")
            if payload:
                rows.append(payload)
        except Exception:
            continue
    if not rows:
        return {"available": False, "message": "No live inference feature logs recorded yet."}
    return evaluate_data_drift(pd.DataFrame(rows))
