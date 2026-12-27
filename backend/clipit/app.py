"""The FastAPI app: every HTTP endpoint the frontend talks to starts here."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import (
    config,
    demo_api,
    jobs,
    plays_api,
    reel_files,
    reels_api,
    scratch,
    signing,
    track_api,
    verify_api,
    videos,
)
from .errors import PlainCrashes
from .storage import get_storage


@asynccontextmanager
async def lifespan(app: FastAPI):
    scratch.clean_scratch()  # half-made reels/debug videos from a render the last run never finished
    scratch.clean_unfinished()  # half an upload, if the server was killed in the middle of it
    # Make the signing key now, not in the middle of a render. (If it went missing after reels were
    # signed, this stops the server with a clear message instead of quietly making a new one.)
    signing.load_or_create_key(get_storage())
    yield
    # Shutting down (or reloading after a code change): stop background jobs so we can quit now.
    # Their records then say "Interrupted, please start again".
    jobs.stop_all()


app = FastAPI(title="ClipIt Verified API", lifespan=lifespan)

# Added first, so it sits inside the CORS middleware below (the last one added is the outermost).
app.add_middleware(PlainCrashes)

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

# Milestone 3: follow the picked player through the whole game (+ fix the track, debug video).
app.include_router(track_api.router)

# Milestone 4: find the best plays, review them, and make a highlight reel with a title card.
app.include_router(plays_api.router)
app.include_router(reels_api.router)
app.include_router(reel_files.router)

# Milestone 5: signed manifests, public verify pages, the public key, and "Check a reel".
app.include_router(verify_api.router)

# Milestone 6: the ready-made demo game.
app.include_router(demo_api.router)
