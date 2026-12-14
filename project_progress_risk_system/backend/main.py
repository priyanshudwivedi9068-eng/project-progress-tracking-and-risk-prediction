"""FastAPI application entry point with CORS, lifespan initialization, and API routers."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import analytics, auth, documents, projects
from backend.authentication.security import hash_password
from config import CORS_ORIGINS, DEFAULT_ADMIN_EMAIL, DEFAULT_ADMIN_PASSWORD, MODEL_VERSION
from database import db


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("project_intelligence_api")


def ensure_default_admin() -> None:
    """Create initial admin account if the users table is empty."""
    db.init_db()
    if not db.list_users():
        pw_hash = hash_password(DEFAULT_ADMIN_PASSWORD)
        uid = db.create_user(
            email=DEFAULT_ADMIN_EMAIL,
            full_name="Platform Administrator",
            password_hash=pw_hash,
            role="Admin",
        )
        logger.info("Seeded default admin user id=%s (%s)", uid, DEFAULT_ADMIN_EMAIL)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_default_admin()
    yield


app = FastAPI(
    title="AI-Powered Project Intelligence & Risk Management API",
    version=MODEL_VERSION,
    description="REST API for PDF Document Intelligence, ML Progress/Delay Forecasting, Risk SHAP Analytics, Historical Tracking, Scenario Simulation, and MLOps.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(projects.router)
app.include_router(documents.router)
app.include_router(analytics.router)


@app.get("/health", tags=["System"])
def health_check():
    return {"status": "ok", "version": MODEL_VERSION}
