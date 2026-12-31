"""Milestone 3, stage A: the slow "detection pass", run ONCE per video as a background job.

We read the whole game film from start to finish, look at about 10 frames per second, and save
everything later steps need into videos/<id>/detections.json.gz:
    - every person YOLO sees, with a tracker id (bytetrack.py) and their jersey colors
    - every ball YOLO sees (Milestone 4 uses them, so it needs no second YOLO pass)
    - how the camera moved since the look before (camera.py)

Following the athlete (tracking.follow) then only reads this file, which is why fixing the track
is instant: no video decoding and no YOLO.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from . import detect
from .bytetrack import ByteTracker
from .camera import CameraMove, CameraWatcher
from .errors import FriendlyError
from .jersey import torso_histogram
from .media import frame_time
from .storage import Storage
from .tracking import Person, SampledFrame

TARGET_SAMPLE_FPS = 10  # look at about 10 frames per second: plenty for sports, 3x less work than 30
DETECTIONS_FILE = "detections.json.gz"

# progress(fraction from 0 to 1, a short message for the screen)
ProgressFn = Callable[[float, str], None]
# detector(frame) -> (people, balls) as Box dicts, like detect.detect_people_and_balls
DetectorFn = Callable[[np.ndarray], tuple[list[dict], list[dict]]]


def sample_step(fps: float, target_fps: float = TARGET_SAMPLE_FPS) -> int:
    """Look at every k-th frame: 30 fps -> every 3rd, 60 fps -> every 6th, 10 fps -> every frame."""
    return max(1, round(fps / target_fps))


def detections_key(video_id: str) -> str:
    return f"videos/{video_id}/{DETECTIONS_FILE}"


def _box(d: dict) -> list[float]:
    return [d["x1"], d["y1"], d["x2"], d["y2"]]


def _frame_record(
    t: float, people: list[dict], balls: list[dict], jerseys: list, ids: list, camera: CameraMove | None
) -> dict:
    return {
        "t": round(t, 4),
        "camera": camera.to_save() if camera else None,
        "people": [
            {
                "box": _box(p),
                "conf": round(p["conf"], 3),
                "track_id": track_id,
                "hist": [round(x, 3) for x in colors],
            }
            for p, colors, track_id in zip(people, jerseys, ids, strict=True)
        ],
        "balls": [{"box": _box(b), "conf": round(b["conf"], 3)} for b in balls],
    }


def run_detection_pass(
    video_path: Path | str, progress: ProgressFn | None = None, detector: DetectorFn | None = None
) -> dict:
    """Read the video once and return the detections file's contents (in original video pixels)."""
    detector = detector or detect.detect_people_and_balls
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise FriendlyError("We couldn't open this film. The file may be damaged.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            raise FriendlyError("The video does not say how many frames per second it has.")
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        step = sample_step(fps)
        tracker, watcher = ByteTracker(frame_rate=fps / step), CameraWatcher()
        frames: list[dict] = []
        width = height = 0
        index = 0
        while True:
            if index % step:
                # Frames we skip are only "grabbed": decoded just enough to move on, which skips
                # the costly conversion into a picture. Reading in order also avoids slow seeks.
                if not cap.grab():
                    break
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                height, width = frame.shape[:2]
                people, balls = detector(frame)
                boxes = [tuple(_box(p)) for p in people]
                jerseys = [torso_histogram(frame, box) for box in boxes]
                camera = watcher.look(frame, boxes)
                ids = tracker.update(boxes, [p["conf"] for p in people], jerseys, camera)
                t = frame_time(cap)
                frames.append(_frame_record(t, people, balls, jerseys, ids, camera))
                if progress:
                    seen, length = round(t), round(total / fps)
                    progress(min(index / total, 1.0), f"Finding players: {seen} of {length} seconds")
            index += 1
    finally:
        cap.release()
    if not frames:
        raise FriendlyError("The video has no frames we can decode.")
    return {
        "fps": round(fps, 3),
        "sample_fps": round(fps / step, 4),
        "frame_step": step,
        "width": width,
        "height": height,
        "frames": frames,
    }


def save_detections(store: Storage, video_id: str, data: dict) -> None:
    """Save as gzip-compressed JSON: about 5x smaller, since the 24 color numbers repeat a lot.

    Level 6, not the default 9: for a 90-minute game that takes 3 seconds instead of 30, and the file is
    only 7% bigger.
    """
    with (
        store.open_write(detections_key(video_id)) as f,
        gzip.GzipFile(fileobj=f, mode="wb", compresslevel=6, mtime=0) as gz,
    ):
        gz.write(json.dumps(data, separators=(",", ":")).encode("utf-8"))


def load_detections(store: Storage, video_id: str) -> dict:
    return json.loads(gzip.decompress(store.read_bytes(detections_key(video_id))))


def to_sampled_frames(data: dict) -> list[SampledFrame]:
    """Turn the saved JSON into the dataclasses tracking.follow works with."""
    return [
        SampledFrame(
            t=frame["t"],
            people=[Person(tuple(p["box"]), p["conf"], p["track_id"], p["hist"]) for p in frame["people"]],
            balls=[Person(tuple(b["box"]), b["conf"], None, None) for b in frame["balls"]],
            camera=CameraMove.from_saved(frame.get("camera")),  # films read before 2026-12-27 have none
        )
        for frame in data["frames"]
    ]
