"""FastAPI JWT authentication, RBAC role guards, and project-level authorization."""

from __future__ import annotations

from typing import Any, Dict, Iterable

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.authentication.security import decode_access_token
from database import db


bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> Dict[str, Any]:
    """Extract and validate authenticated user from Bearer JWT token."""
    if not credentials or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials required.",
        )

    payload = decode_access_token(credentials.credentials)
    if not payload or "uid" not in payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
        )

    user = db.get_user_by_id(int(payload["uid"]))
    if not user or not user.get("is_active"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or inactive.",
        )
    return user


def require_roles(allowed_roles: Iterable[str]):
    """FastAPI dependency enforcing Role-Based Access Control (RBAC)."""
    allowed = set(allowed_roles)

    def _checker(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        if user.get("role") not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.get('role')}' lacks permission for this action.",
            )
        return user

    return _checker


def authorize_project_access(project: Dict[str, Any], user: Dict[str, Any], write: bool = False) -> None:
    """Enforce project-level ownership & role authorization."""
    role = user.get("role", "Viewer")
    if role == "Admin":
        return
    if write and role in ("Viewer", "Analyst"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role '{role}' has read-only access to projects.",
        )
    owner_id = project.get("owner_id")
    if owner_id is not None and int(owner_id) != int(user["id"]) and role not in ("Analyst",):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to access or modify this project.",
        )
