"""FastAPI application factory + lifespan.

Real components are built once at startup (Qdrant + configured providers). Tests
inject their own Components before startup, so the same routes run offline
against stubs. create_app(components=...) is the seam.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from verity.api.dependencies import Components, build_components
from verity.api.routes import router
from verity.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not getattr(app.state, "components", None):
        app.state.components = build_components(get_settings())
    if not getattr(app.state, "counters", None):
        app.state.counters = {"queries": 0, "uploads": 0}
    yield


def create_app(components: Components | None = None) -> FastAPI:
    app = FastAPI(title="Verity", version="0.1.0", lifespan=lifespan)
    if components is not None:
        app.state.components = components
        app.state.counters = {"queries": 0, "uploads": 0}
    app.include_router(router)
    return app


app = create_app()