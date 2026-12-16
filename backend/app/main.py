"""FastAPI application entry point for VeriText-X."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.ml.model import ModelUnavailableError


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Preload the production model once, while keeping health available on load failure."""
    from app.ml.final_production_model import load_final_production_detector

    try:
        application.state.final_model_detector = load_final_production_detector()
        application.state.final_model_load_error = None
    except ModelUnavailableError as exc:
        application.state.final_model_detector = None
        application.state.final_model_load_error = str(exc)
    yield


def _cors_origins() -> list[str]:
    """Read comma-separated allowed browser origins from the environment."""
    configured_origins = os.getenv(
        "BACKEND_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174",
    )
    return [origin.strip() for origin in configured_origins.split(",") if origin.strip()]


app = FastAPI(
    title="VeriText-X API",
    description="API foundation for cross-model AI-generated text detection.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(router)
