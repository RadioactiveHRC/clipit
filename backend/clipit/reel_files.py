"""A finished reel's files: which of them everybody with the link gets, and which only the owner.

    GET /api/reels/<reel_id>/reel.mp4            the reel (blurred, if the athlete asked for that)
    GET /api/reels/<reel_id>/thumb.jpg           a still from it
    GET /api/reels/<reel_id>/original/<key>.mp4  the unblurred reel of a blurred one, for its owner

A reel's link is public: it is printed on every clip. So the unblurred reel needs a secret, a long random
key that only the owner's own pages are told (Reel.original_url). The film's id would have worked as the
secret too, but people send each other download links, and that one would open the whole game.
"""

from __future__ import annotations

import secrets

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from .reels_api import load_reel, reel_key
from .storage import get_storage

router = APIRouter(prefix="/api")


def public_name(reel: dict, name: str) -> str:
    """The file everybody with the link gets: "blurred-reel.mp4" instead of "reel.mp4" for a blurred reel.

    If that file is missing they get a 404. NEVER fall back to the unblurred one.
    """
    return f"blurred-{name}" if reel.get("blur_others") else name


def _send(reel: dict, name: str, media_type: str, **options) -> FileResponse:
    store, key = get_storage(), reel_key(reel["reel_id"], name)
    if reel["status"] != "done" or not store.exists(key):
        raise HTTPException(404, "This reel isn't ready yet.")
    return FileResponse(store.local_path(key), media_type=media_type, **options)


def _send_video(reel: dict, name: str, saved_as: str, download: bool) -> FileResponse:
    """FileResponse answers Range requests (206), so <video> can seek.

    ?download=1 asks the browser to SAVE it as clipit-reel-<id>.mp4. (The website and the API are on
    different addresses, and browsers ignore a link's `download` attribute across addresses.)
    """
    how = "attachment" if download else "inline"
    return _send(reel, name, "video/mp4", filename=saved_as, content_disposition_type=how)


@router.get("/reels/{reel_id}/reel.mp4")
def get_reel_video(reel_id: str, download: bool = False) -> FileResponse:
    reel = load_reel(get_storage(), reel_id)
    # (Safe in a file name: load_reel checked that reel_id is 10 letters and digits.)
    saved_as = (
        f"clipit-reel-{reel_id}-blurred.mp4" if reel.get("blur_others") else f"clipit-reel-{reel_id}.mp4"
    )
    return _send_video(reel, public_name(reel, "reel.mp4"), saved_as, download)


@router.get("/reels/{reel_id}/thumb.jpg")
def get_reel_thumb(reel_id: str) -> FileResponse:
    reel = load_reel(get_storage(), reel_id)
    return _send(reel, public_name(reel, "thumb.jpg"), "image/jpeg")


@router.get("/reels/{reel_id}/original/{key}.mp4")
def get_original(reel_id: str, key: str, download: bool = False) -> FileResponse:
    """The unblurred reel, for whoever has its secret key."""
    reel = load_reel(get_storage(), reel_id)
    saved = reel.get("original_key")  # (a reel without a blur has none: its reel.mp4 is the original)
    # compare_digest takes equally long for every wrong key, so timing gives away nothing.
    if not saved or not secrets.compare_digest(key.encode(), saved.encode()):
        raise HTTPException(404, "Reel not found.")
    return _send_video(reel, "reel.mp4", f"clipit-reel-{reel_id}.mp4", download)
