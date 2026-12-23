"""Serve the dashboard API and packaged frontend.

USAGE: app = create_app(workspace_root=workspace, store_root=store)
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from numereng.assets import viz_static_root
from numereng_viz.routes import create_router
from numereng_viz.services import VizService
from numereng_viz.store_adapter import VizStoreAdapter, VizStoreConfig

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Application entry point
# --------------------------------------------------------------------------- #


def create_app(
    *,
    workspace_root: str | Path | None = None,
    store_root: str | Path | None = None,
) -> FastAPI:
    """Create configured FastAPI app for the dashboard backend."""

    config = VizStoreConfig.from_env(workspace_root=workspace_root, store_root=store_root)
    adapter = VizStoreAdapter(config)
    service = VizService(adapter)
    frontend_root = viz_static_root()

    app = FastAPI(
        title="Numereng Viz API",
        version="0.3.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url="/api/redoc",
    )
    app.state.viz_service = service

    # Overview payloads and frontend bundles are large, repetitive text. Compress
    # them before crossing the remote dashboard connection without caching state.
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=3)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def timing_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Request-Duration-Ms"] = f"{elapsed_ms:.2f}"
        if elapsed_ms > 1000.0:
            logger.warning("Slow API request: %s %s %.1fms", request.method, request.url.path, elapsed_ms)
        return response

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": "numereng-viz-api",
                "workspace_root": str(config.workspace_root),
                "store_root": str(config.store_root),
                "db_exists": adapter.db_path.exists(),
                "read_only": True,
            }
        )

    app.include_router(create_router(service))

    if frontend_root.is_dir():
        static_files = StaticFiles(directory=frontend_root)

        @app.get("/{path:path}")
        def serve_frontend(path: str, request: Request) -> Response:
            candidate = (frontend_root / path.strip("/")).resolve()
            try:
                relative = candidate.relative_to(frontend_root.resolve())
            except ValueError:
                return JSONResponse({"detail": "Not found"}, status_code=404)
            if not candidate.is_file():
                if relative.parts[:1] == ("_app",):
                    return JSONResponse({"detail": "Not found"}, status_code=404, headers={"Cache-Control": "no-store"})
                candidate = frontend_root / "index.html"
            response = static_files.file_response(candidate, candidate.stat(), request.scope)
            response.headers["Cache-Control"] = (
                "public, max-age=31536000, immutable" if relative.parts[:2] == ("_app", "immutable") else "no-cache"
            )
            return response

    else:

        @app.get("/")
        def root() -> JSONResponse:
            return JSONResponse(
                {
                    "service": "numereng-viz-api",
                    "health": "/healthz",
                    "api": "/api",
                }
            )

    return app
