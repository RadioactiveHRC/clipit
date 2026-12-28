"""Milestone 3 endpoints: follow the athlete through the whole game, and let them fix the track.

Files for one video, next to Milestone 2's, under videos/<id>/:
    detections.json.gz   everyone YOLO saw, about 10 times a second (stage A: slow, made once)
    anchors.json         the moments the athlete confirmed "that's me" (the first is their M2 pick)
    track.json           where the athlete is in every sampled frame (stage B: re-made instantly)
    debug.mp4            the film with the athlete boxed, to check the tracking by eye
    debug.json           which track.json debug.mp4 was drawn from (a fingerprint of it)
    jobs/<name>.json     progress of the background jobs "track" and "debug"
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import threading
from functools import partial
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import jobs
from .debug_video import render_debug_video
from .detection_pass import (
    detections_key,
    load_detections,
    run_detection_pass,
    save_detections,
    to_sampled_frames,
)
from .scratch import scratch_dir
from .storage import Storage, get_storage
from .tracking import Anchor, SampledFrame, follow, nearest_frame_index, summarize
from .videos import load_meta, source_key, video_folder

router = APIRouter(prefix="/api")

JOB_NAMES = ("track", "debug", "plays")  # "plays" is Milestone 4 (plays_api.py)
NOT_TRACKED = "This video hasn't been tracked yet. Start tracking first."
DEBUG_OUTDATED = "You fixed the track after this debug video was drawn. Render it again."
# One anchor change at a time, so two quick clicks can't both read the old list and undo each other.
_anchor_lock = threading.Lock()
# The last video's parsed detections stay in memory, so fixing its track again and again is instant.
_cache: dict[str, tuple[tuple[int, int], dict, list[SampledFrame], list[float]]] = {}


# --- The shared API contract (see the Milestone 3 spec). JSON keys are snake_case. ---

BoxList = tuple[float, float, float, float]


class Job(BaseModel):
    name: str
    status: Literal["queued", "running", "done", "error"]
    progress: float
    message: str
    eta_seconds: float | None
    started_at: str | None
    finished_at: str | None
    error: str | None


class AnchorOut(BaseModel):
    t: float
    box: BoxList


class TrackPointOut(BaseModel):
    t: float
    box: BoxList | None
    conf: float
    track_id: int | None
    source: Literal["anchor", "tracker", "reacquired", "lost"]


class TrackSummary(BaseModel):
    coverage: float
    reacquisitions: int
    lost_segments: list[tuple[float, float]]


class Track(BaseModel):
    sample_fps: float
    width: int
    height: int
    anchors: list[AnchorOut]
    points: list[TrackPointOut]
    summary: TrackSummary


class FramePerson(BaseModel):
    id: int
    box: BoxList
    conf: float
    track_id: int | None


class FrameTracks(BaseModel):
    t: float
    width: int
    height: int
    people: list[FramePerson]


class AnchorRequest(BaseModel):
    t: float
    person_id: int


# --- Loading and saving ---


def _key(video_id: str, name: str) -> str:
    return f"{video_folder(video_id)}/{name}"


def _check_time(t: float) -> None:
    if not math.isfinite(t):
        raise HTTPException(400, "t must be a number of seconds.")


def _selection(store: Storage, video_id: str) -> dict:
    key = _key(video_id, "selection.json")
    if not store.exists(key):
        raise HTTPException(400, "Pick your player first.")
    return store.read_json(key)


def load_anchors(store: Storage, video_id: str, selection: dict) -> list[dict]:
    """The saved anchors, or just the player pick if there are none (or the athlete picked again).

    A new pick throws the old fixes away: they were made while following the old pick.
    """
    key = _key(video_id, "anchors.json")
    if store.exists(key):
        saved = store.read_json(key)
        if saved.get("selection") == selection:
            return saved["anchors"]
    box = selection["box"]
    return [{"t": selection["t"], "box": [box["x1"], box["y1"], box["x2"], box["y2"]]}]


def _save_anchors(store: Storage, video_id: str, selection: dict, anchors: list[dict]) -> None:
    store.write_json(_key(video_id, "anchors.json"), {"selection": selection, "anchors": anchors})


def cached_detections(store: Storage, video_id: str) -> tuple[dict, list[SampledFrame], list[float]]:
    """(video facts, sampled frames, their times), read from detections.json.gz or the memory cache."""
    key = detections_key(video_id)
    if not store.exists(key):
        raise HTTPException(404, NOT_TRACKED)
    path = store.local_path(key)
    stat = path.stat()
    stamp = (stat.st_mtime_ns, stat.st_size)  # changes whenever the file is rewritten
    cached = _cache.get(str(path))
    if cached is None or cached[0] != stamp:
        data = load_detections(store, video_id)
        frames = to_sampled_frames(data)
        facts = {k: data[k] for k in ("fps", "sample_fps", "frame_step", "width", "height")}
        _cache.clear()  # one video at a time: a full game is a lot of memory
        cached = _cache[str(path)] = (stamp, facts, frames, [frame.t for frame in frames])
    return cached[1], cached[2], cached[3]


def _point_json(point) -> dict:
    return {
        "t": round(point.t, 4),
        "box": None if point.box is None else [round(v, 1) for v in point.box],
        "conf": round(point.conf, 3),
        "track_id": point.track_id,
        "source": point.source,
    }


def fingerprint(data: bytes) -> str:
    """A short fingerprint of a file's contents: change one byte and it changes completely."""
    return hashlib.sha256(data).hexdigest()[:16]


def _debug_is_current(store: Storage, video_id: str) -> bool:
    """True if debug.mp4 exists and was drawn from the track exactly as it is now."""
    names = ("debug.mp4", "debug.json", "track.json")
    if not all(store.exists(_key(video_id, name)) for name in names):
        return False
    drawn_from = store.read_json(_key(video_id, "debug.json")).get("track")
    return drawn_from == fingerprint(store.read_bytes(_key(video_id, "track.json")))


def _debug_record(store: Storage, video_id: str, record: dict) -> dict:
    """A "done" debug job whose video shows an older track is reported as needing a new render.

    This happens when the athlete fixes the track while the debug video is still being drawn.
    """
    if record["status"] == "done" and not _debug_is_current(store, video_id):
        return {**record, "status": "error", "message": DEBUG_OUTDATED, "error": DEBUG_OUTDATED}
    return record


def refollow(store: Storage, video_id: str) -> dict:
    """Run stage B (follow) from the saved detections and anchors, and save track.json."""
    selection = _selection(store, video_id)
    facts, frames, _ = cached_detections(store, video_id)
    anchors = load_anchors(store, video_id, selection)
    points = follow(frames, [Anchor(a["t"], tuple(a["box"])) for a in anchors])
    summary = summarize(points)
    track = {
        "sample_fps": facts["sample_fps"],
        "width": facts["width"],
        "height": facts["height"],
        "anchors": anchors,
        "points": [_point_json(p) for p in points],
        "summary": {
            "coverage": round(summary["coverage"], 4),
            "reacquisitions": summary["reacquisitions"],
            "lost_segments": [[round(a, 4), round(b, 4)] for a, b in summary["lost_segments"]],
        },
    }
    store.write_json(_key(video_id, "track.json"), track)
    # An old debug video would show the old track, so it goes (one still being drawn is caught
    # later by _debug_record). The track job's "Found you in N%" message gets the new number.
    if not jobs.is_active(video_id, "debug") and not _debug_is_current(store, video_id):
        for name in ("debug.mp4", "debug.json"):
            store.delete(_key(video_id, name))
        store.delete(jobs.job_key(video_id, "debug"))
    jobs.update_done_message(video_id, "track", _done_message(track), store)
    return track


def _done_message(track: dict) -> str:
    found = track["summary"]["coverage"]
    # One tap can cover 25 seconds of a 90-minute game. Rounded, that would say we found nobody at all.
    share = "less than 1%" if 0 < found < 0.01 else f"{round(found * 100)}%"
    return f"Found you in {share} of the game."


# --- Background jobs ---


def _track_job(store: Storage, meta: dict, report: jobs.Reporter) -> str:
    video_id, film = meta["id"], store.local_path(source_key(meta))
    # Not kept in a variable: a full game is over a gigabyte, and refollow() reads it back from the file.
    save_detections(store, video_id, run_detection_pass(film, lambda p, m: report(0.95 * p, m)))
    report(0.97, "Following you through the game...")
    return _done_message(refollow(store, video_id))


def _debug_job(store: Storage, meta: dict, report: jobs.Reporter) -> str:
    video_id = meta["id"]
    detections = load_detections(store, video_id)
    raw_track = store.read_bytes(_key(video_id, "track.json"))  # read once, so the fingerprint matches
    # ffmpeg writes to a temporary file first; only a finished video is copied into storage.
    with scratch_dir(store, "clipit-debug-") as folder:  # storage/tmp, cleaned at startup if we crash
        out = folder / "debug.mp4"
        render_debug_video(store.local_path(source_key(meta)), detections, json.loads(raw_track), out, report)
        with out.open("rb") as src, store.open_write(_key(video_id, "debug.mp4")) as dst:
            shutil.copyfileobj(src, dst)
    store.write_json(_key(video_id, "debug.json"), {"track": fingerprint(raw_track)})
    return "Debug video ready."


# --- Endpoints ---


@router.post("/videos/{video_id}/track", status_code=202, response_model=Job)
def start_tracking(video_id: str) -> dict:
    """Start following the picked player. The slow detection pass only ever runs once per video."""
    meta = load_meta(video_id)
    store = get_storage()
    _selection(store, video_id)
    if store.exists(detections_key(video_id)) and not jobs.is_active(video_id, "track"):
        return jobs.finish_now(video_id, "track", _done_message(refollow(store, video_id)), store)
    return jobs.start_job(video_id, "track", partial(_track_job, store, meta), store)


@router.get("/videos/{video_id}/jobs/{name}", response_model=Job)
def get_job(video_id: str, name: str) -> dict:
    load_meta(video_id)
    record = jobs.read_job(video_id, name) if name in JOB_NAMES else None
    if record is None:
        raise HTTPException(404, "That job hasn't been started.")
    return _debug_record(get_storage(), video_id, record) if name == "debug" else record


@router.get("/videos/{video_id}/track", response_model=Track)
def get_track(video_id: str) -> dict:
    load_meta(video_id)
    store = get_storage()
    key = _key(video_id, "track.json")
    if not store.exists(key):
        raise HTTPException(404, "No track yet. Start tracking first.")
    selection_key = _key(video_id, "selection.json")
    if not store.exists(selection_key) or not store.exists(detections_key(video_id)):
        return store.read_json(key)
    with _anchor_lock:
        track = store.read_json(key)
        if track["anchors"] != load_anchors(store, video_id, store.read_json(selection_key)):
            # The athlete picked a different player since this track was made: follow the new
            # pick now (it takes milliseconds), so a bookmark or the back button can't show the old one.
            track = refollow(store, video_id)
        return track


@router.get("/videos/{video_id}/tracks-at", response_model=FrameTracks)
def tracks_at(video_id: str, t: float) -> dict:
    """Everyone the detection pass saw at the sampled frame nearest t (no new YOLO run)."""
    load_meta(video_id)
    _check_time(t)
    facts, frames, times = cached_detections(get_storage(), video_id)
    frame = frames[nearest_frame_index(times, t)]
    people = [
        {"id": n, "box": list(p.box), "conf": p.conf, "track_id": p.track_id}
        for n, p in enumerate(frame.people)
    ]
    return {"t": frame.t, "width": facts["width"], "height": facts["height"], "people": people}


@router.post("/videos/{video_id}/anchors", response_model=Track)
def add_anchor(video_id: str, body: AnchorRequest) -> dict:
    """ "That's me" at another moment: follow from this person from here on. Re-runs follow instantly."""
    load_meta(video_id)
    _check_time(body.t)
    store = get_storage()
    selection = _selection(store, video_id)
    _, frames, times = cached_detections(store, video_id)
    with _anchor_lock:
        index = nearest_frame_index(times, body.t)
        frame = frames[index]
        if not 0 <= body.person_id < len(frame.people):
            raise HTTPException(400, f"There is no person {body.person_id} at that moment.")
        new = {"t": frame.t, "box": list(frame.people[body.person_id].box)}
        anchors = load_anchors(store, video_id, selection)
        same = [n for n, a in enumerate(anchors) if nearest_frame_index(times, a["t"]) == index]
        if same:  # a new anchor at the same moment replaces the old one
            anchors[same[0]] = new
            anchors = [a for n, a in enumerate(anchors) if n not in same[1:]]
        else:
            anchors.append(new)
        _save_anchors(store, video_id, selection, anchors)
        return refollow(store, video_id)


@router.delete("/videos/{video_id}/anchors", response_model=Track)
def delete_anchor(video_id: str, t: float) -> dict:
    """Undo a fix. The first anchor can't be removed: it is the athlete's own player pick."""
    load_meta(video_id)
    _check_time(t)
    store = get_storage()
    selection = _selection(store, video_id)
    _, _, times = cached_detections(store, video_id)
    with _anchor_lock:
        index = nearest_frame_index(times, t)
        anchors = load_anchors(store, video_id, selection)
        same = [n for n, a in enumerate(anchors) if nearest_frame_index(times, a["t"]) == index]
        if not same:
            raise HTTPException(404, "There is no anchor at that moment.")
        if 0 in same:
            raise HTTPException(400, "The first anchor is your player pick. Pick again to change it.")
        _save_anchors(store, video_id, selection, [a for n, a in enumerate(anchors) if n not in same])
        return refollow(store, video_id)


@router.post("/videos/{video_id}/debug-video", status_code=202, response_model=Job)
def start_debug_video(video_id: str) -> dict:
    meta = load_meta(video_id)
    store = get_storage()
    if not store.exists(_key(video_id, "track.json")) or not store.exists(detections_key(video_id)):
        raise HTTPException(400, "Run tracking first.")
    record = jobs.start_job(video_id, "debug", partial(_debug_job, store, meta), store)
    return _debug_record(store, video_id, record)


@router.get("/videos/{video_id}/debug.mp4")
def get_debug_video(video_id: str) -> FileResponse:
    """The debug video. FileResponse answers Range requests (206), so <video> can seek."""
    load_meta(video_id)
    store = get_storage()
    if not _debug_is_current(store, video_id):  # missing, or drawn from an older track
        raise HTTPException(404, "No debug video for this track yet.")
    return FileResponse(store.local_path(_key(video_id, "debug.mp4")), media_type="video/mp4")
