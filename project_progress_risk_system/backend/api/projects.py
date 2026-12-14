"""Project CRUD and portfolio summary REST endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.authentication.dependencies import authorize_project_access, get_current_user, require_roles
from backend.schemas.api_models import ProjectCreateRequest, ProjectUpdateRequest
from database import db
from services.project_service import (
    get_portfolio_dashboard_summary,
    get_project_full_detail,
    save_new_project_with_items,
    update_project_and_reanalyze,
)


router = APIRouter(prefix="/api/v1/projects", tags=["Projects"])


@router.get("")
def list_portfolio_projects(
    search: str = "",
    status_filter: str = "All",
    current_user=Depends(get_current_user),
):
    owner_scope = None if current_user["role"] in ("Admin", "Analyst") else int(current_user["id"])
    rows = db.list_projects(search=search, status=status_filter, owner_id=owner_scope)
    summary = get_portfolio_dashboard_summary()
    return {"projects": rows, "portfolio_kpis": {k: v for k, v in summary.items() if k != "projects"}}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_project(
    payload: ProjectCreateRequest,
    current_user=Depends(require_roles(["Admin", "Project Manager"])),
):
    data = payload.model_dump(exclude={"tasks", "milestones"})
    data["owner_id"] = current_user["id"]
    tasks = [t.model_dump() for t in payload.tasks]
    milestones = [m.model_dump() for m in payload.milestones]

    ok, res = save_new_project_with_items(data, tasks, milestones)
    if not ok:
        raise HTTPException(status_code=400, detail=res.get("errors", ["Invalid project payload"]))

    db.insert_audit_log(
        "PROJECT_CREATED",
        "project",
        str(res["project_id"]),
        user_id=current_user["id"],
        user_email=current_user["email"],
        details={"name": payload.name},
    )
    return res


@router.get("/{project_id}")
def get_project_detail(project_id: int, current_user=Depends(get_current_user)):
    detail = get_project_full_detail(project_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Project not found.")
    authorize_project_access(detail["project"], current_user, write=False)
    return detail


@router.patch("/{project_id}")
def update_project(
    project_id: int,
    payload: ProjectUpdateRequest,
    current_user=Depends(require_roles(["Admin", "Project Manager"])),
):
    existing = db.get_project(project_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Project not found.")
    authorize_project_access(existing, current_user, write=True)

    updates = payload.model_dump(exclude={"tasks", "milestones"}, exclude_none=True)
    tasks = [t.model_dump() for t in payload.tasks] if payload.tasks is not None else None
    milestones = [m.model_dump() for m in payload.milestones] if payload.milestones is not None else None

    ok, res = update_project_and_reanalyze(project_id, project_updates=updates or None, tasks=tasks, milestones=milestones)
    if not ok:
        raise HTTPException(status_code=400, detail=res.get("errors", ["Update failed"]))

    db.insert_audit_log(
        "PROJECT_UPDATED",
        "project",
        str(project_id),
        user_id=current_user["id"],
        user_email=current_user["email"],
    )
    return res


@router.delete("/{project_id}")
def remove_project(
    project_id: int,
    current_user=Depends(require_roles(["Admin", "Project Manager"])),
):
    existing = db.get_project(project_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Project not found.")
    authorize_project_access(existing, current_user, write=True)

    db.delete_project(project_id)
    db.insert_audit_log(
        "PROJECT_DELETED",
        "project",
        str(project_id),
        user_id=current_user["id"],
        user_email=current_user["email"],
    )
    return {"deleted": True, "project_id": project_id}
