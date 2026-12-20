"""Milestone 4 endpoints, part 1: find the athlete's best plays, and let them approve, skip or trim each one.

Files for one video, next to Milestone 3's, under videos/<id>/:
    plays.json        every second's scores and the plays found, with the athlete's decisions
    jobs/plays.json   progress of the background job "plays"

plays.json remembers a fingerprint of the track it was made from. If the athlete fixes the track
afterwards, GET /plays says stale: true, so the website can offer to find plays again.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from datetime import UTC, datetime
from functools import partial

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from . import audio, jobs, track_api
from .detection_pass import detections_key
from .play_scores import (
    ball_scores,
    combine_scores,
    effective_weights,
    loudness_from_windows,
    speed_scores,
    visibility,
)
from .plays import REASON_TEXT, carry_over, find_plays, reasons_for
from .storage import Storage, get_storage
from .tracking import TrackPoint
from .videos import load_meta, source_key, video_folder

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)

STATUSES = ("pending", "approved", "rejected")
MIN_TRIM_SECONDS, MAX_TRIM_SECONDS = 2.0, 15.0
NO_TRACK = "Find yourself in the game first (start tracking), then find plays."
# One change to plays.json at a time, so a trim and a finishing job can't overwrite each other.
_plays_lock = threading.Lock()


# --- The shared API contract (see the Milestone 4 spec). JSON keys are snake_case. ---


class ScoreSecond(BaseModel):
    t: float
    speed: float
    ball: float
    audio: float
    visible: float
    total: float


class Signals(BaseModel):
    speed: float
    ball: float
    audio: float


class Span(BaseModel):
    start: float
    end: float


class Play(BaseModel):
    id: str
    start: float
    end: float
    peak_t: float
    score: float
    rank: int
    reasons: list[str]
    breakdown: Signals
    status: str
    original: Span


class Plays(BaseModel):
    video_id: str
    created_at: str  # when these plays were found; POST /reels can send it back (see reels_api)
    stale: bool
    has_audio: bool
    weights: Signals
    seconds: list[ScoreSecond]
    plays: list[Play]


class PlayChange(BaseModel):
    status: str | None = None
    start: float | None = None
    end: float | None = None


# --- Loading and saving ---


def plays_key(video_id: str) -> str:
    return f"{video_folder(video_id)}/plays.json"


def load_plays(store: Storage, video_id: str) -> dict:
    """The saved plays.json, or a 404 if plays were never found for this video."""
    if not store.exists(plays_key(video_id)):
        raise HTTPException(404, "No plays yet. Find plays first.")
    return store.read_json(plays_key(video_id))


def track_fingerprint(store: Storage, video_id: str) -> str | None:
    """A fingerprint of the athlete's track as it is now, or None if there is no usable track.

    Picking a different player (Milestone 2) also counts as a change: the saved track is then
    for the old pick, even before anyone re-opens the track page.
    """
    track_key = f"{video_folder(video_id)}/track.json"
    selection_key = f"{video_folder(video_id)}/selection.json"
    if not store.exists(track_key) or not store.exists(selection_key):
        return None
    raw = store.read_bytes(track_key)
    anchors = track_api.load_anchors(store, video_id, store.read_json(selection_key))
    if json.loads(raw)["anchors"] != anchors:
        return None
    return track_api.fingerprint(raw)


def _with_stale(store: Storage, plays: dict) -> dict:
    current = track_fingerprint(store, plays["video_id"])
    return {**plays, "stale": current is None or current != plays["track"]}


# --- Scoring a game ---


def _points(track: dict) -> list[TrackPoint]:
    points = []
    for p in track["points"]:
        box = None if p["box"] is None else tuple(p["box"])
        points.append(TrackPoint(p["t"], box, p["conf"], p["track_id"], p["source"]))
    return points


def _r(value: float) -> float:
    return round(float(value), 3)


def score_game(track: dict, frames: list, window_db, duration: float) -> tuple[list[dict], bool]:
    """Every second's signals and total, as ScoreSecond dicts. Also says whether there was sound."""
    points = _points(track)
    has_audio = window_db is not None
    speed = speed_scores(points, frames, duration)
    ball = ball_scores(points, frames, duration)
    loud = loudness_from_windows(window_db, audio.SAMPLE_RATE, duration) if has_audio else [0.0] * len(speed)
    seen = visibility(points, duration)
    totals = combine_scores(speed, ball, loud, seen, has_audio=has_audio)
    seconds = [
        {"t": float(i), "speed": _r(s), "ball": _r(b), "audio": _r(a), "visible": _r(v), "total": _r(total)}
        for i, (s, b, a, v, total) in enumerate(zip(speed, ball, loud, seen, totals, strict=True))
    ]
    return seconds, has_audio


def build_plays(seconds: list[dict], duration: float) -> list[dict]:
    """Find the plays (plays.find_plays) and describe each one the way the website shows it."""
    plays = []
    for rank, window in enumerate(find_plays([s["total"] for s in seconds], duration), start=1):
        peak = seconds[int(window.peak_t)]
        breakdown = {name: peak[name] for name in REASON_TEXT}
        plays.append({
            "id": f"p{rank}",
            "start": window.start,
            "end": window.end,
            "peak_t": window.peak_t,
            "score": _r(window.score),
            "rank": rank,
            "reasons": reasons_for(breakdown),
            "breakdown": breakdown,
            "status": "pending",
            "original": {"start": window.start, "end": window.end},
        })  # fmt: skip
    return plays


def _plays_job(store: Storage, meta: dict, report: jobs.Reporter) -> str:
    video_id, duration = meta["id"], meta["duration"]
    listening = "Listening to the crowd..."
    report(0.01, listening)
    source = store.local_path(source_key(meta))
    try:
        window_db = audio.read_loudness(source, duration, lambda p: report(0.01 + 0.85 * p, listening))
    except RuntimeError:
        # A damaged sound track shouldn't stop us: speed and the ball still work without it.
        logger.exception("Could not read the sound of video %s; finding plays without it", video_id)
        window_db = None
    report(0.9, "Scoring every second of the game...")
    raw_track = store.read_bytes(f"{video_folder(video_id)}/track.json")  # read once: the fingerprint matches
    _, frames, _ = track_api.cached_detections(store, video_id)
    seconds, has_audio = score_game(json.loads(raw_track), frames, window_db, duration)
    plays = build_plays(seconds, duration)
    with _plays_lock:
        # Finding plays again keeps the athlete's decisions on the same moments.
        if store.exists(plays_key(video_id)):
            plays = carry_over(plays, store.read_json(plays_key(video_id))["plays"])
        store.write_json(plays_key(video_id), {
            "video_id": video_id,
            "track": track_api.fingerprint(raw_track),
            "created_at": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "has_audio": has_audio,
            # Rounded, so the page sees 0.4 and not 0.39999999999999997.
            "weights": {name: _r(w) for name, w in effective_weights(has_audio=has_audio).items()},
            "seconds": seconds,
            "plays": plays,
        })  # fmt: skip
    found = len(plays)
    return f"Found {found} play{'s' if found != 1 else ''}." if found else "No standout plays found."


# --- Endpoints ---


@router.post("/videos/{video_id}/plays", status_code=202, response_model=track_api.Job)
def start_finding_plays(video_id: str) -> dict:
    """Score every second and pick the best plays, as the background job "plays"."""
    meta = load_meta(video_id)
    store = get_storage()
    if jobs.is_active(video_id, "track"):
        raise HTTPException(400, "Tracking is still running. Find plays when it's done.")
    if not store.exists(detections_key(video_id)):
        raise HTTPException(400, NO_TRACK)
    try:
        track_api.get_track(video_id)  # follows the current pick first if it changed (milliseconds)
    except HTTPException:
        raise HTTPException(400, NO_TRACK) from None
    return jobs.start_job(video_id, "plays", partial(_plays_job, store, meta), store)


@router.get("/videos/{video_id}/plays", response_model=Plays)
def get_plays(video_id: str) -> dict:
    load_meta(video_id)
    store = get_storage()
    return _with_stale(store, load_plays(store, video_id))


def _check_change(change: PlayChange, play: dict, duration: float) -> tuple[str, float, float]:
    """The play's new (status, start, end), or a 400 with a plain-English reason."""
    status = play["status"] if change.status is None else change.status
    if status not in STATUSES:
        raise HTTPException(400, "Status must be pending, approved or rejected.")
    if change.start is None and change.end is None:
        return status, play["start"], play["end"]  # Keep / Skip only: the times stay as they are
    start = play["start"] if change.start is None else change.start
    end = play["end"] if change.end is None else change.end
    if not (math.isfinite(start) and math.isfinite(end)):
        raise HTTPException(400, "Start and end must be numbers of seconds.")
    if not 0 <= start < end <= duration:
        raise HTTPException(400, f"A clip must start before it ends, inside the game (0 to {duration:g} s).")
    if not MIN_TRIM_SECONDS - 1e-9 <= end - start <= MAX_TRIM_SECONDS + 1e-9:
        raise HTTPException(400, f"A clip must be {MIN_TRIM_SECONDS:g} to {MAX_TRIM_SECONDS:g} seconds long.")
    return status, round(start, 3), round(end, 3)


@router.patch("/videos/{video_id}/plays/{play_id}", response_model=Play)
def change_play(video_id: str, play_id: str, change: PlayChange) -> dict:
    """Approve, reject or trim one play. Leave a field out to keep it as it is."""
    meta = load_meta(video_id)
    store = get_storage()
    with _plays_lock:
        plays = load_plays(store, video_id)
        play = next((p for p in plays["plays"] if p["id"] == play_id), None)
        if play is None:
            raise HTTPException(404, "There is no play with that id.")
        play["status"], play["start"], play["end"] = _check_change(change, play, meta["duration"])
        store.write_json(plays_key(video_id), plays)
    return play


def current_spans(store: Storage, video_id: str) -> tuple[str, dict[str, dict]]:
    """(when the plays were found, {play id: play}) as saved right now, for making a reel from each
    play's CURRENT trim."""
    with _plays_lock:
        plays = load_plays(store, video_id)
    return plays["created_at"], {play["id"]: play for play in plays["plays"]}
