"""Authentication, user management, and audit-log API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.authentication.dependencies import get_current_user, require_roles
from backend.authentication.security import create_access_token, hash_password, verify_password
from backend.schemas.api_models import UserLoginRequest, UserRegisterRequest, UserRoleUpdateRequest
from config import USER_ROLES
from database import db


router = APIRouter(prefix="/api/v1/auth", tags=["Authentication & Users"])


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register_user(payload: UserRegisterRequest):
    if payload.role not in USER_ROLES:
        raise HTTPException(status_code=400, detail=f"Unsupported role '{payload.role}'.")
    if db.get_user_by_email(payload.email):
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    # Self-registration defaults non-privileged unless no users exist yet (bootstrap admin)
    existing_users = db.list_users()
    assigned_role = "Admin" if not existing_users else ("Viewer" if payload.role == "Admin" else payload.role)

    pw_hash = hash_password(payload.password)
    uid = db.create_user(
        email=payload.email,
        full_name=payload.full_name,
        password_hash=pw_hash,
        role=assigned_role,
    )
    db.insert_audit_log("USER_REGISTERED", "user", str(uid), user_id=uid, user_email=payload.email, details={"role": assigned_role})
    token = create_access_token(subject=payload.email, user_id=uid, role=assigned_role)
    return {"access_token": token, "token_type": "bearer", "user": {"id": uid, "email": payload.email, "full_name": payload.full_name, "role": assigned_role}}


@router.post("/login")
def login_user(payload: UserLoginRequest):
    user = db.get_user_by_email(payload.email)
    if not user or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if not user.get("is_active"):
        raise HTTPException(status_code=403, detail="User account is disabled.")

    db.insert_audit_log("USER_LOGIN", "user", str(user["id"]), user_id=user["id"], user_email=user["email"])
    token = create_access_token(subject=user["email"], user_id=user["id"], role=user["role"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": user["id"], "email": user["email"], "full_name": user["full_name"], "role": user["role"]},
    }


@router.get("/me")
def get_me(current_user=Depends(get_current_user)):
    return {
        "id": current_user["id"],
        "email": current_user["email"],
        "full_name": current_user["full_name"],
        "role": current_user["role"],
        "is_active": bool(current_user["is_active"]),
    }


@router.get("/users")
def list_all_users(_admin=Depends(require_roles(["Admin"]))):
    return {"users": db.list_users()}


@router.patch("/users/{user_id}")
def update_user(user_id: int, payload: UserRoleUpdateRequest, admin=Depends(require_roles(["Admin"]))):
    if payload.role and payload.role not in USER_ROLES:
        raise HTTPException(status_code=400, detail=f"Invalid role '{payload.role}'.")
    ok = db.update_user_role_status(user_id, role=payload.role, is_active=payload.is_active)
    if not ok:
        raise HTTPException(status_code=404, detail="User not found or no fields changed.")
    db.insert_audit_log(
        "USER_UPDATED",
        "user",
        str(user_id),
        user_id=admin["id"],
        user_email=admin["email"],
        details=payload.model_dump(exclude_none=True),
    )
    return {"updated": True}


@router.get("/audit-logs")
def get_audit_logs(limit: int = 100, _admin=Depends(require_roles(["Admin"]))):
    return {"logs": db.list_audit_logs(limit=limit)}
