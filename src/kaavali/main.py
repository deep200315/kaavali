"""FastAPI app factory."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from kaavali import __version__
from kaavali.api.router import api_router
from kaavali.config import get_settings
from kaavali.db.session import get_engine


def create_app() -> FastAPI:
    settings = get_settings()  # validates the environment at startup
    get_engine()
    app = FastAPI(title="Kaavali", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[f"http://{host}:{settings.web_port}" for host in ("localhost", "127.0.0.1")],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.include_router(api_router)
    return app


app = create_app()
