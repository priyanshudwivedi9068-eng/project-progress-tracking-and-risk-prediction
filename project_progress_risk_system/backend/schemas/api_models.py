"""Pydantic schemas for authentication, projects, snapshots, simulation, and analytics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class UserRegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    full_name: str = Field(..., min_length=2, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)
    role: str = Field(default="Project Manager")


class UserLoginRequest(BaseModel):
    email: str
    password: str


class UserRoleUpdateRequest(BaseModel):
    role: Optional[str] = None
    is_active: Optional[bool] = None


class TaskPayload(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    description: str = ""
    deadline: Optional[str] = None
    status: str = "Not Started"
    dependencies: List[str] = Field(default_factory=list)


class MilestonePayload(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    description: str = ""
    deadline: Optional[str] = None
    status: str = "Pending"


class ProjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: str = ""
    project_manager: str = ""
    project_type: str = "Software Development"
    project_complexity: str = "Medium"
    start_date: Optional[str] = None
    deadline: Optional[str] = None
    planned_duration: Optional[int] = None
    elapsed_duration: Optional[int] = None
    budget: Optional[float] = Field(default=None, ge=0)
    budget_spent: float = Field(default=0.0, ge=0)
    resource_info: str = ""
    resource_utilization: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    tasks: List[TaskPayload] = Field(default_factory=list)
    milestones: List[MilestonePayload] = Field(default_factory=list)


class ProjectUpdateRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    project_manager: Optional[str] = None
    project_type: Optional[str] = None
    project_complexity: Optional[str] = None
    start_date: Optional[str] = None
    deadline: Optional[str] = None
    elapsed_duration: Optional[int] = None
    budget: Optional[float] = Field(default=None, ge=0)
    budget_spent: Optional[float] = Field(default=None, ge=0)
    resource_utilization: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    tasks: Optional[List[TaskPayload]] = None
    milestones: Optional[List[MilestonePayload]] = None


class SnapshotCreateRequest(BaseModel):
    snapshot_date: Optional[str] = None
    week_label: str = ""
    notes: str = ""


class ScenarioSimulationRequest(BaseModel):
    extend_deadline_days: int = Field(default=0, ge=-180, le=365)
    new_resource_utilization: Optional[float] = Field(default=None, ge=0.1, le=1.5)
    budget_adjustment: float = 0.0
    complete_overdue_tasks: int = Field(default=0, ge=0)
    complete_delayed_milestones: int = Field(default=0, ge=0)
