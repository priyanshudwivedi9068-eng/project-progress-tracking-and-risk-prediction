"""Page 10: Settings, Authentication Status, User RBAC Management, and Audit Logs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.authentication.security import create_access_token, hash_password, verify_password
from backend.main import ensure_default_admin
from config import API_BASE_URL, DATABASE_URL, MODEL_VERSION, USER_ROLES
from database import db
from utils.ui_theme import apply_page_theme


st.set_page_config(page_title="Settings & User Management", page_icon="⚙️", layout="wide")
apply_page_theme(
    "Settings, Security & User Management",
    "Manage platform authentication, role-based access control (RBAC), audit trails, and system configuration.",
)

ensure_default_admin()

tab_auth, tab_users, tab_audit, tab_sys = st.tabs(
    ["Sign In / Register", "User Management (RBAC)", "Audit Logs", "Platform Configuration"]
)

with tab_auth:
    current_user = st.session_state.get("auth_user")
    if current_user:
        st.success(f"Signed in as **{current_user['full_name']}** ({current_user['email']}) — Role: **{current_user['role']}**")
        if st.button("Sign Out"):
            st.session_state.pop("auth_user", None)
            st.session_state.pop("auth_token", None)
            st.rerun()
    else:
        c1, c2 = st.columns(2)
        with c1:
            with st.form("ui_login_form"):
                st.markdown("**Sign In**")
                l_email = st.text_input("Email")
                l_pw = st.text_input("Password", type="password")
                if st.form_submit_button("Sign In", type="primary"):
                    user = db.get_user_by_email(l_email)
                    if user and verify_password(l_pw, user["password_hash"]) and user["is_active"]:
                        token = create_access_token(user["email"], user["id"], user["role"])
                        st.session_state["auth_user"] = user
                        st.session_state["auth_token"] = token
                        db.insert_audit_log("UI_LOGIN", "user", str(user["id"]), user_id=user["id"], user_email=user["email"])
                        st.success("Signed in successfully.")
                        st.rerun()
                    else:
                        st.error("Invalid credentials or disabled account.")
        with c2:
            with st.form("ui_register_form"):
                st.markdown("**Create New User Account**")
                r_name = st.text_input("Full Name")
                r_email = st.text_input("Email Address")
                r_pw = st.text_input("Password (min 6 chars)", type="password")
                r_role = st.selectbox("Requested Role", options=[r for r in USER_ROLES if r != "Admin"])
                if st.form_submit_button("Register Account"):
                    if db.get_user_by_email(r_email):
                        st.error("Email already registered.")
                    else:
                        try:
                            pw_hash = hash_password(r_pw)
                            uid = db.create_user(r_email, r_name or r_email, pw_hash, role=r_role)
                            db.insert_audit_log("UI_USER_CREATED", "user", str(uid), user_id=uid, user_email=r_email)
                            st.success(f"Created user {r_email} with role {r_role}.")
                        except ValueError as exc:
                            st.error(str(exc))

with tab_users:
    users = db.list_users()
    if users:
        st.dataframe(pd.DataFrame(users), width="stretch", hide_index=True)
    else:
        st.info("No users found.")

with tab_audit:
    logs = db.list_audit_logs(limit=100)
    if logs:
        st.dataframe(pd.DataFrame(logs), width="stretch", hide_index=True)
    else:
        st.info("No audit log events recorded yet.")

with tab_sys:
    st.markdown(
        f"""
        - **Model Version:** `{MODEL_VERSION}`
        - **Database URL:** `{DATABASE_URL.split('@')[-1] if '@' in DATABASE_URL else DATABASE_URL}`
        - **FastAPI Backend Base URL:** `{API_BASE_URL}`
        - **Supported RBAC Roles:** `{", ".join(USER_ROLES)}`
        """
    )
