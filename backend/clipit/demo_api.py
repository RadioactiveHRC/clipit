"""Demo mode endpoints. The demo itself is built by `make demo` (see clipit/demo).

    GET /api/demo                      is there a demo, and where are its pages?
    GET /api/demo/samples/<name>.mp4   a copy of the demo reel to try on "Check a reel"

A film's id is normally kept private, because it opens the whole game (see verify_api.py). The demo's film
id is shown on purpose: the game is drawn by code, nobody real is in it, and visitors should be able to walk
through the tracking and plays pages too.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .demo.build import sample_key, saved_demo
from .demo.samples import EXPECTED
from .storage import get_storage

router = APIRouter(prefix="/api/demo")


class Demo(BaseModel):
    ready: bool
    video_id: str | None = None
    reel_id: str | None = None
    samples: list[str] = []


@router.get("", response_model=Demo)
def get_demo() -> dict:
    """{"ready": false} until `make demo` has been run. That's not an error: the site works without it."""
    demo = saved_demo(get_storage())
    return {"ready": True, **demo} if demo else {"ready": False}


@router.get("/samples/{name}.mp4")
def get_sample(name: str) -> FileResponse:
    store = get_storage()
    if name not in EXPECTED or not store.exists(sample_key(name)):  # only our own names reach storage
        raise HTTPException(404, "That demo video isn't here.")
    return FileResponse(store.local_path(sample_key(name)), media_type="video/mp4")
