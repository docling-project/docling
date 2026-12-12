# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

from docling_serve.app import create_app
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from web.ocr_review import router as ocr_router
from web.provenance import router as provenance_router
from web.semantic_api import router as semantic_router


def create_workspace() -> FastAPI:
    """Serve the workspace and its conversion API from the same origin."""
    app = create_app()
    app.include_router(ocr_router)
    app.include_router(semantic_router)
    app.include_router(provenance_router)
    assets = Path(__file__).resolve().parent / "static"
    app.mount("/workspace", StaticFiles(directory=assets, html=True), name="workspace")
    return app
