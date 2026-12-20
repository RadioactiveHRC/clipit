"""A tiny background job runner, for work that takes minutes (like reading a whole game film).

The website starts a job, gets an answer right away, and then asks "how far along is it?" every
second or so. Each job's status is saved as a small JSON file, videos/<id>/jobs/<name>.json:
    { name, status: "queued"|"running"|"done"|"error", progress: 0..1, message,
      eta_seconds, started_at, finished_at, error }

Only ONE job runs at a time: YOLO already keeps every CPU core busy, so two at once would each
go at half speed and make the laptop crawl.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from .errors import FriendlyError
from .storage import Storage, get_storage

QUEUED, RUNNING, DONE, ERROR = "queued", "running", "done", "error"
INTERRUPTED = "Interrupted, please start again"
CRASHED = "Something went wrong while working on your video. Please try again."
MIN_SAVE_INTERVAL_S = 0.5  # save progress at most twice a second (tests set 0 to see every step)
RUN_INLINE = False  # tests set True: the job then finishes before start_job returns

logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clipit-job")
# Jobs queued or running in THIS server process. A saved record that says "running" but is not in
# here was left behind by a server that stopped (or restarted) halfway through.
_active: set[str] = set()
_lock = threading.Lock()
# Set while the server shuts down. Python waits for a running job before it quits, so without this a
# code reload (uvicorn --reload) could hang for minutes until a long detection pass finished.
_stopping = threading.Event()

Reporter = Callable[[float, str], None]  # report(progress from 0 to 1, message)
JobWork = Callable[[Reporter], str]  # does the work, returns the final "done" message


def job_key(video_id: str, name: str) -> str:
    return f"videos/{video_id}/jobs/{name}.json"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _record(name: str, status: str, message: str, **extra) -> dict:
    record = {
        "name": name,
        "status": status,
        "progress": 0.0,
        "message": message,
        "eta_seconds": None,
        "started_at": None,
        "finished_at": None,
        "error": None,
    }
    record.update(extra)
    return record


class Interrupted(Exception):
    """Raised inside a job when the server is shutting down."""


def stop_all() -> None:
    """Ask every job to stop at its next progress update (called when the server shuts down)."""
    _stopping.set()


def is_active(video_id: str, name: str) -> bool:
    return job_key(video_id, name) in _active


def read_job(video_id: str, name: str, store: Storage | None = None) -> dict | None:
    """The job's saved record, or None if it was never started."""
    store = store or get_storage()
    key = job_key(video_id, name)
    with _lock:  # so a job can't finish between reading its record and checking _active
        if not store.exists(key):
            return None
        record = store.read_json(key)
        if record["status"] in (QUEUED, RUNNING) and key not in _active:
            record.update(status=ERROR, error=INTERRUPTED, message=INTERRUPTED, eta_seconds=None)
            store.write_json(key, record)
        return record


def finish_now(video_id: str, name: str, message: str, store: Storage | None = None) -> dict:
    """Record a job that was quick enough to do right away (it is "done" as soon as it starts)."""
    store = store or get_storage()
    now = _now()
    record = _record(name, DONE, message, progress=1.0, started_at=now, finished_at=now)
    store.write_json(job_key(video_id, name), record)
    return record


def update_done_message(video_id: str, name: str, message: str, store: Storage | None = None) -> None:
    """Change a finished job's message (say, the new coverage after a fix). Running jobs are left alone."""
    store = store or get_storage()
    key = job_key(video_id, name)
    with _lock:
        if key in _active or not store.exists(key):
            return
        record = store.read_json(key)
        if record["status"] == DONE and record["message"] != message:
            store.write_json(key, {**record, "message": message})


def start_job(video_id: str, name: str, work: JobWork, store: Storage | None = None) -> dict:
    """Queue `work` to run in the background. If this job is already queued or running, nothing
    new starts and its current record is returned instead (so a double click can't run it twice)."""
    store = store or get_storage()
    key = job_key(video_id, name)
    _stopping.clear()  # someone is starting a job, so the server is up
    with _lock:
        if key in _active and store.exists(key):
            return store.read_json(key)
        record = _record(name, QUEUED, "Waiting for the computer to be free...")
        store.write_json(key, record)
        _active.add(key)
    if RUN_INLINE:
        _run(store, video_id, record, work)
        return store.read_json(key)
    _executor.submit(_run, store, video_id, record, work)
    return record


class _Progress:
    """The `report` function handed to a job: saves progress and estimates the time left."""

    def __init__(self, store: Storage, key: str, record: dict) -> None:
        self.store, self.key, self.record = store, key, record
        self.started = time.monotonic()
        self.last_save = 0.0

    def __call__(self, progress: float, message: str) -> None:
        if _stopping.is_set():
            raise Interrupted(INTERRUPTED)
        progress = min(max(progress, 0.0), 1.0)
        elapsed = time.monotonic() - self.started
        # If 25% took 30 s, the other 75% will take about 90 s more. Too early to guess below 1%.
        eta = round(elapsed * (1 - progress) / progress, 1) if progress >= 0.01 else None
        self.record.update(progress=round(progress, 4), message=message, eta_seconds=eta)
        if time.monotonic() - self.last_save >= MIN_SAVE_INTERVAL_S:
            self.last_save = time.monotonic()
            self.store.write_json(self.key, self.record)


def _run(store: Storage, video_id: str, record: dict, work: JobWork) -> None:
    key = job_key(video_id, record["name"])
    record = {**record, "status": RUNNING, "message": "Starting...", "started_at": _now()}
    store.write_json(key, record)
    report = _Progress(store, key, record)
    try:
        if _stopping.is_set():
            raise Interrupted(INTERRUPTED)  # the server stopped while this job was still waiting
        message = work(report)
        final = {**report.record, "status": DONE, "progress": 1.0, "message": message, "eta_seconds": None}
    except Interrupted:
        final = {
            **report.record,
            "status": ERROR,
            "message": INTERRUPTED,
            "error": INTERRUPTED,
            "eta_seconds": None,
        }
    except FriendlyError as exc:  # a problem we explain to the athlete in plain words
        logger.warning("Job %s failed: %s", key, exc)
        final = {**report.record, "status": ERROR, "message": "Something went wrong.", "eta_seconds": None}
        final["error"] = str(exc)
    except Exception:  # any crash must end up in the record, or the website waits forever
        # The details (maybe ffmpeg output or file paths) go to the server log, not the public record.
        logger.exception("Job %s failed", key)
        final = {**report.record, "status": ERROR, "message": "Something went wrong.", "eta_seconds": None}
        final["error"] = CRASHED
    final["finished_at"] = _now()
    with _lock:
        store.write_json(key, final)
        _active.discard(key)
