"""The FastAPI app: every HTTP endpoint the frontend talks to starts here."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import config, videos

app = FastAPI(title="ClipIt Verified API")

# The frontend runs on a different port, so the browser needs permission to call us.
# People type both "localhost" and "127.0.0.1", so allow the 127.0.0.1 spelling too.
allowed_origins = {config.FRONTEND_ORIGIN, config.FRONTEND_ORIGIN.replace("localhost", "127.0.0.1")}
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(allowed_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    """A quick check that the server is up."""
    return {"ok": True}


# Milestone 2: upload a video, see a frame with people boxed, pick your player (+ GET /api/config).
app.include_router(videos.router)
