"""Web UI: a FastAPI server that streams a swarm run to the browser as Server-Sent Events."""

from .app import create_app

__all__ = ["create_app"]
