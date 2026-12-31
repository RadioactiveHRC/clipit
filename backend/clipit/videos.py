"""Milestone 2 endpoints: upload a game film, look at a frame, and click on your player.

Files for one video live under videos/<id>/ in storage:
    source.mp4 (or .mov)   the original upload, byte for byte
    meta.json              VideoMeta (without the selection)
    frames/<t_ms>.jpg      a snapshot of the frame at t milliseconds
    frames/<t_ms>.json     the people YOLO found in that snapshot
    selection.json         which person the athlete clicked on
"""

import math
import os
import re
import secrets
import threading
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel
from python_multipart.exceptions import FormParserError

from . import detect, media
from .hashing import CHUNK_SIZE, RunningHash
from .storage import Storage, get_storage
from .uploads import FileFieldReader, UploadTooLarge, limited_body, save_piece

router = APIRouter(prefix="/api")

ACCEPTED_EXTENSIONS = (".mp4", ".mov")
CONTENT_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime"}
# A phone films about 130 MB a minute at 1080p, so 90 minutes are close to 12 GB.
MAX_UPLOAD_MB = int(os.environ.get("CLIPIT_MAX_UPLOAD_MB", str(12 * 1024)))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
# A multipart upload adds a little extra around the file (field name, boundaries).
FORM_OVERHEAD_BYTES = 64 * 1024
NO_ROOM_MESSAGE = "There isn't enough free space for that video on this computer. Free some up and try again."
NO_FILE_MESSAGE = 'Send the video in a form field named "file".'
DEFAULT_FRAME_T = 2.0
END_MARGIN_S = 0.05  # stay just before the very end, where the last frame can be missing

# Ids come from secrets.token_hex(6): exactly 12 lowercase hex characters. Checking this before
# touching storage means a request like /api/videos/..%2F..%2Fetc can never reach the disk.
VIDEO_ID_PATTERN = re.compile(r"[0-9a-f]{12}")
FRAME_NAME_PATTERN = re.compile(r"[0-9]{1,9}")

# One detection at a time: YOLO already uses every CPU core, and this stops a double click (or
# React's dev mode, which fetches twice) from running the same detection twice.
_detect_lock = threading.Lock()


# --- The shared API contract (see the Milestone 2 spec). JSON keys are snake_case. ---


class Box(BaseModel):
    id: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float


class Selection(BaseModel):
    t: float
    box: Box


class VideoMeta(BaseModel):
    id: str
    filename: str
    sha256: str
    size_bytes: int
    duration: float
    fps: float
    width: int
    height: int
    uploaded_at: str
    selection: Selection | None


class FrameDetections(BaseModel):
    t: float
    width: int
    height: int
    image_url: str
    boxes: list[Box]


class SelectionRequest(BaseModel):
    t: float
    box_id: int


class UploadConfig(BaseModel):
    max_upload_mb: int
    accepted: list[str]


# --- Small pure helpers (easy to unit-test) ---


def video_folder(video_id: str) -> str:
    return f"videos/{video_id}"


def clean_filename(raw: str) -> str:
    """Keep only the file's own name (some browsers send a full path) and cap its length.

    A name that is too long loses its start, because the end says what kind of file it is (.mp4).
    """
    return raw.replace("\\", "/").rsplit("/", 1)[-1].strip()[-200:]


def extension_of(filename: str) -> str:
    return os.path.splitext(filename)[1].lower()


def snap_time(t: float, duration: float) -> float:
    """Clamp t to [0, duration - 0.05] and round to 0.1 s, so nearby clicks share one cache entry."""
    latest = max(0.0, duration - END_MARGIN_S)
    snapped = round(min(max(t, 0.0), latest), 1)
    if snapped > latest:  # rounding up can step past the end, so step back down instead
        snapped = math.floor(latest * 10) / 10
    return snapped


def cut_off_message(stopped_at: float, duration: float) -> str:
    stop, length = (f"{int(t) // 60}:{int(t) % 60:02d}" for t in (stopped_at, duration))
    return (
        f"This film stops at {stop}, but it should be {length} long. "
        "The file looks cut off. Please download or copy it again."
    )


def too_large_message() -> str:
    size = f"{MAX_UPLOAD_MB / 1024:g} GB" if MAX_UPLOAD_MB >= 1024 else f"{MAX_UPLOAD_MB} MB"
    return f"That video is too big. The limit is {size}. Upload each half of the game by itself."


# --- Loading what we saved ---


def check_video_id(video_id: str) -> None:
    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise HTTPException(404, "Video not found.")


def load_meta(video_id: str) -> dict:
    """The saved metadata for a video, or a 404. The id is checked before storage is touched."""
    check_video_id(video_id)
    store = get_storage()
    key = f"{video_folder(video_id)}/meta.json"
    if not store.exists(key):
        raise HTTPException(404, "Video not found.")
    return store.read_json(key)


def video_response(store: Storage, meta: dict) -> dict:
    selection_key = f"{video_folder(meta['id'])}/selection.json"
    selection = store.read_json(selection_key) if store.exists(selection_key) else None
    return {**meta, "selection": selection}


def source_key(meta: dict) -> str:
    # The upload was saved as source + its (already checked) extension.
    return f"{video_folder(meta['id'])}/source{extension_of(meta['filename'])}"


# --- The two steps `make demo` (clipit/demo) also uses ---


def save_film_record(store: Storage, meta: dict, sha256: str, size_bytes: int, info: dict) -> dict:
    """Write meta.json: which exact file this film is, and its basic facts."""
    meta = {
        **meta,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "duration": info["duration"],
        "fps": info["fps"],
        "width": info["width"],
        "height": info["height"],
        "uploaded_at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }
    store.write_json(f"{video_folder(meta['id'])}/meta.json", meta)
    return meta


def people_at(store: Storage, meta: dict, t: float) -> dict:
    """The frame at t seconds (saved as a picture) plus every person YOLO found in it. Cached per 0.1 s."""
    t = snap_time(t, meta["duration"])
    t_ms = round(t * 1000)
    json_key = f"{video_folder(meta['id'])}/frames/{t_ms}.json"
    if not store.exists(json_key):
        with _detect_lock:
            if not store.exists(json_key):  # another request may have finished it while we waited
                try:
                    frame = media.read_frame_at(store.local_path(source_key(meta)), t)
                except ValueError as exc:
                    raise HTTPException(400, f"{exc} Try a different time.") from exc
                # Save the picture first and the JSON last: the JSON is what marks the cache as done.
                with store.open_write(f"{video_folder(meta['id'])}/frames/{t_ms}.jpg") as f:
                    f.write(media.encode_jpeg(frame))
                height, width = frame.shape[:2]
                boxes = detect.detect_people(frame)
                store.write_json(json_key, {"t": t, "width": width, "height": height, "boxes": boxes})
    return store.read_json(json_key)


# --- Endpoints ---


@router.get("/config", response_model=UploadConfig)
def upload_config() -> dict:
    """Upload rules, so the website can warn about a bad file before sending gigabytes."""
    return {"max_upload_mb": MAX_UPLOAD_MB, "accepted": list(ACCEPTED_EXTENSIONS)}


async def receive_file(request: Request, store: Storage, video_id: str) -> tuple[str, RunningHash]:
    """Stream the upload's "file" field straight into storage, fingerprinting it on the way in.

    Returns the cleaned filename and the fingerprint. The video is written to disk once, with no
    temporary copy, and a bad or too-big upload is refused the moment we can tell, not after all
    of it has arrived.
    """
    try:
        reader = FileFieldReader(request.headers.get("content-type", ""))
    except ValueError:
        raise HTTPException(400, NO_FILE_MESSAGE) from None
    body = limited_body(request, MAX_UPLOAD_BYTES + FORM_OVERHEAD_BYTES)
    try:
        # Step 1: read until the file's own headers arrive, so its name is checked before we save anything.
        pending = bytearray()
        async for chunk in body:
            pending += reader.feed(chunk)
            if reader.filename is not None:
                break
        if reader.filename is None:
            raise HTTPException(400, NO_FILE_MESSAGE)
        filename = clean_filename(reader.filename)
        if extension_of(filename) not in ACCEPTED_EXTENSIONS:
            raise HTTPException(400, "Only .mp4 and .mov videos are accepted.")

        # Step 2: save the rest as it arrives. Writing happens on a worker thread in ~1 MB batches,
        # so a big upload never makes the server freeze for anyone else.
        running = RunningHash()
        with store.open_write(source_key({"id": video_id, "filename": filename})) as dst:
            async for chunk in body:
                pending += reader.feed(chunk)
                if len(pending) >= CHUNK_SIZE:
                    await run_in_threadpool(save_piece, dst, running, pending, MAX_UPLOAD_BYTES)
                    pending.clear()
            await run_in_threadpool(save_piece, dst, running, pending, MAX_UPLOAD_BYTES)
            if not reader.finished:
                raise HTTPException(400, "The upload stopped before the end of the file. Please try again.")
    except FormParserError:
        raise HTTPException(400, "That upload was not a valid file form.") from None
    except UploadTooLarge:
        raise HTTPException(413, too_large_message()) from None
    return filename, running


@router.post("/videos", status_code=201, response_model=VideoMeta)
async def upload_video(request: Request) -> dict:
    """Save an uploaded game film, fingerprint it with SHA-256, and read its basic facts."""
    # Browsers send the total size up front, so an obviously too-big file is refused before
    # we read any of it. (Uploads without that header are still counted byte by byte.)
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES + FORM_OVERHEAD_BYTES:
        raise HTTPException(413, too_large_message())

    store = get_storage()
    if declared.isdigit() and int(declared) > store.free_bytes():
        raise HTTPException(507, NO_ROOM_MESSAGE)
    video_id = secrets.token_hex(6)
    while store.exists(video_folder(video_id)):  # practically never happens, but cheap to check
        video_id = secrets.token_hex(6)

    try:
        filename, running = await receive_file(request, store, video_id)
        meta = {"id": video_id, "filename": filename}
        try:
            # Opening the video blocks, so it runs on a worker thread too.
            info = await run_in_threadpool(media.probe_video, store.local_path(source_key(meta)))
        except ValueError as exc:
            raise HTTPException(400, f"We couldn't read that file as a video. {exc}") from exc
        stopped_at = await run_in_threadpool(media.stops_early, store.local_path(source_key(meta)))
        if stopped_at is not None:
            raise HTTPException(400, cut_off_message(stopped_at, info["duration"]))
    except BaseException:
        store.delete(video_folder(video_id))  # never leave half an upload behind
        raise

    meta = save_film_record(store, meta, running.hexdigest(), running.size_bytes, info)
    return {**meta, "selection": None}


@router.get("/videos/{video_id}", response_model=VideoMeta)
def get_video(video_id: str) -> dict:
    meta = load_meta(video_id)
    return video_response(get_storage(), meta)


@router.get("/videos/{video_id}/frame", response_model=FrameDetections)
def get_frame(video_id: str, request: Request, t: float = DEFAULT_FRAME_T) -> dict:
    """The frame at t seconds plus every person YOLO found in it."""
    meta = load_meta(video_id)
    if math.isnan(t):
        raise HTTPException(400, "t must be a number of seconds.")
    found = people_at(get_storage(), meta, t)
    # Built per request (not cached) so the link matches whatever address the browser used.
    image_url = str(request.url_for("frame_image", video_id=video_id, name=str(round(found["t"] * 1000))))
    return {**found, "image_url": image_url}


@router.get("/videos/{video_id}/frames/{name}.jpg")
def frame_image(video_id: str, name: str) -> FileResponse:
    check_video_id(video_id)
    if not FRAME_NAME_PATTERN.fullmatch(name):
        raise HTTPException(404, "Frame not found.")
    store = get_storage()
    key = f"{video_folder(video_id)}/frames/{name}.jpg"
    if not store.exists(key):
        raise HTTPException(404, "Frame not found.")
    return FileResponse(store.local_path(key), media_type="image/jpeg")


@router.post("/videos/{video_id}/selection", response_model=VideoMeta)
def select_player(video_id: str, body: SelectionRequest) -> dict:
    """Remember which box (person) the athlete clicked on, at which moment."""
    meta = load_meta(video_id)
    store = get_storage()
    if not math.isfinite(body.t):
        raise HTTPException(400, "t must be a number of seconds.")
    t = snap_time(body.t, meta["duration"])
    json_key = f"{video_folder(video_id)}/frames/{round(t * 1000)}.json"
    if not store.exists(json_key):
        raise HTTPException(400, "Load that frame first, then pick a player from it.")
    boxes = store.read_json(json_key)["boxes"]
    box = next((b for b in boxes if b["id"] == body.box_id), None)
    if box is None:
        raise HTTPException(400, f"There is no box {body.box_id} in that frame.")
    store.write_json(f"{video_folder(video_id)}/selection.json", {"t": t, "box": box})
    return video_response(store, meta)


@router.get("/videos/{video_id}/source")
def get_source(video_id: str) -> FileResponse:
    """The original upload. FileResponse answers Range requests (206), so <video> can seek."""
    meta = load_meta(video_id)
    path = get_storage().local_path(source_key(meta))
    if not path.exists():
        raise HTTPException(404, "Video file not found.")
    return FileResponse(path, media_type=CONTENT_TYPES[extension_of(meta["filename"])])
