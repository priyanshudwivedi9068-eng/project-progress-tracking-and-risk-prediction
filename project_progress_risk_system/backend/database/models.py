"""SQLAlchemy 2.0 ORM schema covering Users, Projects, Tasks, Milestones, Snapshots, Predictions, Risk, Docs, Models, Audit."""

from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all ORM entities."""


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    full_name = Column(String(255), nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False, default="Project Manager")
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    projects = relationship("Project", back_populates="owner")


class Project(Base):
    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, autoincrement=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    name = Column(String(255), nullable=False)
    description = Column(Text, default="")
    project_manager = Column(String(255), default="")
    project_type = Column(String(120), nullable=False, default="Software Development")
    project_complexity = Column(String(50), nullable=False, default="Medium")
    start_date = Column(String(32), nullable=True)
    deadline = Column(String(32), nullable=True)
    planned_duration = Column(Integer, nullable=True)
    elapsed_duration = Column(Integer, nullable=True)
    budget = Column(Float, nullable=True)
    budget_spent = Column(Float, nullable=False, default=0.0)
    resource_info = Column(Text, default="")
    resource_utilization = Column(Float, nullable=True)
    status = Column(String(50), nullable=False, default="Active")
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    owner = relationship("User", back_populates="projects")
    tasks = relationship("Task", back_populates="project", cascade="all, delete-orphan")
    milestones = relationship("Milestone", back_populates="project", cascade="all, delete-orphan")
    snapshots = relationship("ProjectSnapshot", back_populates="project", cascade="all, delete-orphan")
    documents = relationship("Document", back_populates="project", cascade="all, delete-orphan")
    predictions = relationship("Prediction", back_populates="project", cascade="all, delete-orphan")
    risk_assessments = relationship("RiskAssessment", back_populates="project", cascade="all, delete-orphan")


class Task(Base):
    __tablename__ = "tasks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    description = Column(Text, default="")
    deadline = Column(String(32), nullable=True)
    status = Column(String(50), nullable=False, default="Not Started")
    dependencies_json = Column(Text, default="[]")
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    project = relationship("Project", back_populates="tasks")


class Milestone(Base):
    __tablename__ = "milestones"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    description = Column(Text, default="")
    deadline = Column(String(32), nullable=True)
    status = Column(String(50), nullable=False, default="Pending")
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    project = relationship("Project", back_populates="milestones")


class ProjectSnapshot(Base):
    __tablename__ = "project_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    snapshot_date = Column(String(32), nullable=False)
    week_label = Column(String(64), nullable=False, default="")
    total_tasks = Column(Integer, nullable=False, default=0)
    completed_tasks = Column(Integer, nullable=False, default=0)
    overdue_tasks = Column(Integer, nullable=False, default=0)
    total_milestones = Column(Integer, nullable=False, default=0)
    completed_milestones = Column(Integer, nullable=False, default=0)
    delayed_milestones = Column(Integer, nullable=False, default=0)
    budget_spent = Column(Float, nullable=False, default=0.0)
    resource_utilization = Column(Float, nullable=True)
    actual_progress = Column(Float, nullable=False, default=0.0)
    estimated_progress = Column(Float, nullable=True)
    delay_probability = Column(Float, nullable=True)
    notes = Column(Text, default="")
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    project = relationship("Project", back_populates="snapshots")


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    uploaded_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    file_name = Column(String(255), nullable=False)
    file_size_bytes = Column(Integer, nullable=False, default=0)
    page_count = Column(Integer, nullable=False, default=0)
    is_scanned = Column(Boolean, nullable=False, default=False)
    extraction_confidence = Column(Float, nullable=False, default=1.0)
    extraction_warnings_json = Column(Text, default="[]")
    uploaded_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    project = relationship("Project", back_populates="documents")


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    actual_progress = Column(Float, nullable=False)
    estimated_progress = Column(Float, nullable=False)
    progress_status = Column(String(64), nullable=False)
    remaining_work_pct = Column(Float, nullable=False)
    schedule_deviation_pct = Column(Float, nullable=False)
    expected_completion_date = Column(String(32), nullable=True)
    delay_probability = Column(Float, nullable=False)
    delay_prediction = Column(Integer, nullable=False)
    decision_threshold = Column(Float, nullable=False, default=0.35)
    risk_category = Column(String(32), nullable=False)
    model_version = Column(String(32), nullable=False, default="2.0.0")
    model_versions_json = Column(Text, default="{}")
    feature_payload_json = Column(Text, default="{}")
    predicted_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    project = relationship("Project", back_populates="predictions")


class RiskAssessment(Base):
    __tablename__ = "risk_analysis"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    overall_risk_score = Column(Float, nullable=False)
    risk_severity = Column(String(32), nullable=False)
    risk_category = Column(String(32), nullable=False)
    delay_probability = Column(Float, nullable=False)
    risk_indicators_json = Column(Text, nullable=False)
    contributing_factors_json = Column(Text, nullable=False)
    recommendations_json = Column(Text, nullable=False)
    explanation = Column(Text, nullable=False)
    analyzed_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    project = relationship("Project", back_populates="risk_assessments")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(120), nullable=False, index=True)
    version = Column(String(32), nullable=False)
    algorithm = Column(String(120), nullable=False)
    dataset_source = Column(String(255), nullable=False)
    metrics_json = Column(Text, nullable=False)
    artifact_path = Column(String(255), nullable=False)
    registered_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    user_email = Column(String(255), nullable=True)
    action = Column(String(120), nullable=False, index=True)
    resource_type = Column(String(80), nullable=False)
    resource_id = Column(String(64), nullable=True)
    details_json = Column(Text, default="{}")
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


Index("idx_snapshots_proj_date", ProjectSnapshot.project_id, ProjectSnapshot.snapshot_date)
