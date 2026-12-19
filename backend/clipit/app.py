"""The FastAPI app: every HTTP endpoint the frontend talks to starts here."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import config

app = FastAPI(title="ClipIt Verified API")

# The frontend runs on a different port, so the browser needs permission to call us.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[config.FRONTEND_ORIGIN],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    """A quick check that the server is up."""
    return {"ok": True}
