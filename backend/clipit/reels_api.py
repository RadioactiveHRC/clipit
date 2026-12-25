"""Milestone 4 endpoints, part 2: who the athlete is (for the title card), and making highlight reels.

Files:
    videos/<id>/player.json    name, number, position, class year
    videos/<id>/reels.json     the ids of this video's reels, oldest first
    reels/<reel_id>/reel.json  the Reel record (status, progress, where every clip came from)
    reels/<reel_id>/reel.mp4   the finished reel
    reels/<reel_id>/thumb.jpg  a still from the middle of the first clip

A reel id is 10 random letters and digits (about 3.6 quadrillion possibilities), made with the
`secrets` module so nobody can guess another athlete's reel: verify pages will be unlisted.
"""

from __future__ import annotations

import logging
import re
import secrets
import shutil
import string
import threading
from datetime import UTC, datetime
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import config, jobs, media, overlays, reel_render
from .audio import has_audio_stream
from .errors import FriendlyError
from .player_info import PlayerError, check_player
from .plays_api import current_spans
from .reel_render import ClipPlan
from .scratch import scratch_dir
from .storage import Storage, get_storage
from .videos import load_meta, source_key, video_folder

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)

REEL_ID = re.compile(r"[a-z0-9]{10}")
ALPHABET = string.ascii_lowercase + string.digits
MAX_CLIPS = 20
MAX_REEL_SECONDS = 180.0  # clips only, not counting the title card: recruiters skim
INTERRUPTED = "Interrupted, please start again"
# Reel records will be public (verify pages), so a failed render saves only this. The details
# (ffmpeg's error, which names files on the server) go to the server log.
RENDER_FAILED = "We couldn't cut one of the clips. Try again, or trim it a little."
SIGN_FAILED = "We couldn't sign your reel. Please try again."
PLAYS_CHANGED = "Your plays were found again since this page opened. Reload the page and pick again."
# Reels queued or rendering in THIS server process: reel id -> video id. A reel that says
# "rendering" but isn't in here was cut off by a restart. The lock makes "is one already being made
# for this video?" and "reserve it" one step. It is never held while a reel renders.
_reel_lock = threading.Lock()
_rendering: dict[str, str] = {}


# --- The shared API contract (see the Milestone 4 spec). JSON keys are snake_case. ---


class PlayerInfo(BaseModel):
    name: str
    number: str
    position: str
    grad_year: int | None


class ReelClip(BaseModel):
    index: int
    play_id: str | None
    source_start: float
    source_end: float
    reel_start: float
    reel_end: float


class PublicReel(BaseModel):
    """A reel as anyone with its link sees it: never the film's id (that opens the whole game)."""

    reel_id: str
    status: str
    error: str | None
    progress: float
    created_at: str
    player: PlayerInfo
    short_url: str
    width: int
    height: int
    fps: float
    duration: float | None
    title_card_seconds: float
    clips: list[ReelClip]


class Reel(PublicReel):
    video_id: str  # only from the game's own pages (/videos/<id>/reels), which already know it


# --- Small helpers ---


def reel_key(reel_id: str, name: str = "reel.json") -> str:
    return f"reels/{reel_id}/{name}"


def player_key(video_id: str) -> str:
    return f"{video_folder(video_id)}/player.json"


def index_key(video_id: str) -> str:
    return f"{video_folder(video_id)}/reels.json"


def short_url(reel_id: str) -> str:
    """ "localhost:3000/v/k3j9x2m4qa": the public site's address without "https://", short enough to type."""
    host = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", config.PUBLIC_BASE_URL).rstrip("/")
    return f"{host}/v/{reel_id}"


def new_reel_id(store: Storage) -> str:
    while True:
        reel_id = "".join(secrets.choice(ALPHABET) for _ in range(10))
        if not store.exists(f"reels/{reel_id}"):  # practically never taken, but cheap to check
            return reel_id


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _player_or_400(raw: object) -> dict:
    try:
        return check_player(raw)
    except PlayerError as exc:
        raise HTTPException(400, str(exc)) from None


def _load_reel(store: Storage, reel_id: str) -> dict:
    """The saved reel, or a 404. The id is checked BEFORE storage is touched."""
    if not REEL_ID.fullmatch(reel_id) or not store.exists(reel_key(reel_id)):
        raise HTTPException(404, "Reel not found.")
    with _reel_lock:
        # Ask "is it being made?" BEFORE reading: the job saves "done" before it leaves _rendering.
        running = reel_id in _rendering
        reel = store.read_json(reel_key(reel_id))
        if reel["status"] == "rendering" and not running:
            # The server stopped (or restarted) while this reel was being made.
            reel.update(status="error", error=INTERRUPTED)
            store.write_json(reel_key(reel_id), reel)
    return reel


def _seconds(frames: int, rate: Fraction) -> float:
    return float(Fraction(frames) / rate)


def _clip_rows(clips: list[dict], title_seconds: float, seconds: list[float]) -> list[dict]:
    """ReelClip rows: where each clip sits in the reel, given how long each clip part is."""
    rows, start = [], title_seconds
    for n, (clip, length) in enumerate(zip(clips, seconds, strict=True)):
        rows.append({
            "index": n,
            "play_id": clip["play_id"],
            "source_start": round(clip["source_start"], 6),
            "source_end": round(clip["source_end"], 6),
            "reel_start": round(start, 6),
            "reel_end": round(start + length, 6),
        })  # fmt: skip
        start += length
    return rows


# --- The background job that renders one reel ---


def _reel_job(store: Storage, meta: dict, reel_id: str, report: jobs.Reporter) -> str:
    reel = store.read_json(reel_key(reel_id))

    def save(**changes) -> None:
        reel.update(changes)
        store.write_json(reel_key(reel_id), reel)

    def progress(fraction: float, message: str) -> None:
        report(fraction * 0.97, message)
        save(progress=round(fraction * 0.97, 3))

    failed = RENDER_FAILED  # what to tell the athlete if something below breaks
    try:
        size, rate = (reel["width"], reel["height"]), Fraction(reel["rate"])
        plans = [ClipPlan(**clip) for clip in reel["plan"]]
        with scratch_dir(store, "clipit-reel-") as scratch:  # storage/tmp, cleaned at startup if we crash
            folder = Path(scratch)
            overlays.title_card(size, reel["player"], reel["short_url"]).save(folder / "title.png")
            badge = overlays.badge(size, reel["short_url"])
            badge.save(folder / "badge.png")
            badge_xy = overlays.badge_position(size, badge.size)
            out = folder / "reel.mp4"
            seconds = reel_render.render_reel(
                store.local_path(source_key(meta)), Fraction(reel["source_rate"]), plans,
                size=size, rate=rate, title_png=folder / "title.png", badge_png=folder / "badge.png",
                badge_xy=badge_xy, has_audio=reel["has_audio"], folder=folder, out=out, progress=progress,
                start=reel.get("video_start", 0.0),
            )  # fmt: skip
            clips = _clip_rows(reel["plan"], seconds[0], seconds[1:])
            # The thumbnail: the middle of the first clip, as the reel shows it (badge and all).
            middle = (clips[0]["reel_start"] + clips[0]["reel_end"]) / 2
            thumb = media.encode_jpeg(media.read_frame_at(out, middle), quality=85)
            with out.open("rb") as src, store.open_write(reel_key(reel_id, "reel.mp4")) as dst:
                shutil.copyfileobj(src, dst)
        with store.open_write(reel_key(reel_id, "thumb.jpg")) as f:
            f.write(thumb)
        save(
            duration=round(sum(seconds), 6), title_card_seconds=round(seconds[0], 6), clips=clips,
            # Where the badge sits, so Milestone 5 can blank it out before comparing frames.
            badge={"x": badge_xy[0], "y": badge_xy[1], "width": badge.size[0], "height": badge.size[1]},
        )  # fmt: skip
        # Milestone 5: sign the manifest and cut the public source segments BEFORE saying "done".
        failed = SIGN_FAILED
        report(0.98, "Signing the reel...")
        from . import manifest  # imported here: manifest.py imports this file

        manifest.ensure_signed(store, reel_id)
        save(status="done", progress=1.0, error=None)
        return "Reel ready."
    except jobs.Interrupted:
        save(status="error", error=INTERRUPTED)
        raise
    except Exception:
        logger.exception("Reel %s failed", reel_id)
        save(status="error", error=failed)
        raise FriendlyError(failed) from None  # the job record gets the friendly text too
    finally:
        with _reel_lock:
            _rendering.pop(reel_id, None)


def _plan_reel(store: Storage, meta: dict, reel_id: str, player: dict, spans: list[dict]) -> dict:
    """Everything the render job needs, decided up front, saved as the reel's first reel.json."""
    source = store.local_path(source_key(meta))
    source_rate, frame_count = reel_render.read_rate(source)
    rate = reel_render.output_rate(source_rate)
    size = reel_render.output_size(meta["width"], meta["height"])
    plans = [
        reel_render.plan_clip(span["id"], span["start"], span["end"], source_rate, rate, frame_count)
        for span in spans
    ]
    title_seconds = _seconds(max(1, round(reel_render.TITLE_SECONDS * rate)), rate)
    plan_rows = [vars(plan) for plan in plans]
    # Until the parts are measured, reel times are what we expect them to be.
    clips = _clip_rows(plan_rows, title_seconds, [_seconds(p.out_frames, rate) for p in plans])
    return {
        "reel_id": reel_id,
        "video_id": meta["id"],
        "source_sha256": meta["sha256"],  # which exact original file these clips were cut from
        "status": "rendering",
        "error": None,
        "progress": 0.0,
        "created_at": _now(),
        "player": player,
        "short_url": short_url(reel_id),
        "width": size[0],
        "height": size[1],
        "fps": round(float(rate), 3),
        "rate": str(rate),  # exact, like "30000/1001"
        "source_rate": str(source_rate),
        "has_audio": has_audio_stream(source),
        # When the first picture appears in the file (usually 0). source_start/source_end count
        # from that picture, like the frame numbers everywhere else.
        "video_start": round(reel_render.video_start(source), 6),
        "duration": None,
        "title_card_seconds": round(title_seconds, 6),
        "clips": clips,
        "plan": plan_rows,
    }


# --- Endpoints ---


@router.get("/videos/{video_id}/player", response_model=PlayerInfo)
def get_player(video_id: str) -> dict:
    load_meta(video_id)
    store = get_storage()
    if not store.exists(player_key(video_id)):
        raise HTTPException(404, "No player info saved yet.")
    return store.read_json(player_key(video_id))


@router.put("/videos/{video_id}/player", response_model=PlayerInfo)
def save_player(video_id: str, body: Annotated[Any, Body()]) -> dict:
    """Save the name, number, position and class year shown on the title card."""
    load_meta(video_id)
    player = _player_or_400(body)
    get_storage().write_json(player_key(video_id), player)
    return player


def _check_play_ids(raw: object, plays: dict[str, dict]) -> list[dict]:
    """The chosen plays in reel order, using each one's CURRENT trim. 400 with a reason otherwise."""
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise HTTPException(400, 'play_ids must be a list of play ids, like ["p1", "p3"].')
    if not 1 <= len(raw) <= MAX_CLIPS:
        raise HTTPException(400, f"Pick 1 to {MAX_CLIPS} plays for a reel.")
    if len(set(raw)) != len(raw):
        raise HTTPException(400, "Each play can only be in the reel once.")
    unknown = [play_id for play_id in raw if play_id not in plays]
    if unknown:
        raise HTTPException(400, f"There is no play {unknown[0][:12]!r}. Find plays again and pick again.")
    chosen = [plays[play_id] for play_id in raw]
    total = sum(play["end"] - play["start"] for play in chosen)
    if total > MAX_REEL_SECONDS + 1e-6:
        limit = f"{MAX_REEL_SECONDS:.0f} s"
        raise HTTPException(400, f"Those clips add up to {total:.0f} s. Keep a reel to {limit} or less.")
    return chosen


@router.post("/videos/{video_id}/reels", status_code=202, response_model=Reel)
def create_reel(video_id: str, body: Annotated[Any, Body()]) -> dict:
    """Start making a reel from these plays, in this order. Also saves the player info."""
    meta = load_meta(video_id)
    store = get_storage()
    if not isinstance(body, dict):
        raise HTTPException(400, "Send {player, play_ids}.")
    player = _player_or_400(body.get("player"))
    try:
        found_at, plays = current_spans(store, video_id)
    except HTTPException:
        raise HTTPException(400, "Find plays first, then pick the ones for your reel.") from None
    # Play ids are p1, p2, ... in rank order each time plays are found. If they were found again
    # (say, in another tab) after this page loaded, "p3" may now be a different moment.
    if body.get("plays_created_at", found_at) != found_at:
        raise HTTPException(400, PLAYS_CHANGED)
    spans = _check_play_ids(body.get("play_ids"), plays)
    reel_id = new_reel_id(store)
    reel = _plan_reel(store, meta, reel_id, player, spans)
    with _reel_lock:
        if video_id in _rendering.values() or jobs.is_active(video_id, "reel"):
            raise HTTPException(409, "Another reel for this game is still being made. Try again soon.")
        _rendering[reel_id] = video_id
        store.write_json(player_key(video_id), player)
        store.write_json(reel_key(reel_id), reel)
        known = store.read_json(index_key(video_id))["reel_ids"] if store.exists(index_key(video_id)) else []
        store.write_json(index_key(video_id), {"reel_ids": [*known, reel_id]})
    try:
        jobs.start_job(video_id, "reel", partial(_reel_job, store, meta, reel_id), store)
    except Exception:  # the job never started, so nothing will ever take it off the list
        with _reel_lock:
            _rendering.pop(reel_id, None)
        raise
    return store.read_json(reel_key(reel_id))  # (in tests, the job has already finished here)


@router.get("/videos/{video_id}/reels", response_model=list[Reel])
def list_reels(video_id: str) -> list[dict]:
    """This video's reels, newest first (for "Your reels")."""
    load_meta(video_id)
    store = get_storage()
    if not store.exists(index_key(video_id)):
        return []
    reel_ids = store.read_json(index_key(video_id))["reel_ids"]
    return [_load_reel(store, reel_id) for reel_id in reversed(reel_ids) if store.exists(reel_key(reel_id))]


@router.get("/reels/{reel_id}", response_model=PublicReel)
def get_reel(reel_id: str) -> dict:
    return _load_reel(get_storage(), reel_id)


def _finished_file(reel_id: str, name: str) -> Path:
    store = get_storage()
    reel = _load_reel(store, reel_id)
    if reel["status"] != "done" or not store.exists(reel_key(reel_id, name)):
        raise HTTPException(404, "This reel isn't ready yet.")
    return store.local_path(reel_key(reel_id, name))


@router.get("/reels/{reel_id}/reel.mp4")
def get_reel_video(reel_id: str, download: bool = False) -> FileResponse:
    """The reel. FileResponse answers Range requests (206), so <video> can seek.

    ?download=1 asks the browser to SAVE it as clipit-reel-<id>.mp4. (The website and the API are on
    different addresses, and browsers ignore a link's `download` attribute across addresses.)
    """
    return FileResponse(
        _finished_file(reel_id, "reel.mp4"),
        media_type="video/mp4",
        filename=f"clipit-reel-{reel_id}.mp4",  # safe: reel_id is 10 checked letters and digits
        content_disposition_type="attachment" if download else "inline",
    )


@router.get("/reels/{reel_id}/thumb.jpg")
def get_reel_thumb(reel_id: str) -> FileResponse:
    return FileResponse(_finished_file(reel_id, "thumb.jpg"), media_type="image/jpeg")
