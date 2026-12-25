"""Find the people in a video frame with YOLO, a fast object-detection AI model.

We use the smallest YOLO11 model ("n" for nano) on the CPU, so it runs on any laptop with no GPU.
"""

import os
import threading
from pathlib import Path

import cv2
import numpy as np

from . import config

# The weights are a downloaded cache, not user data, so they live in a fixed local folder
# (gitignored) instead of going through the Storage interface.
WEIGHTS_PATH = Path(config.STORAGE_DIR) / "models" / "yolo11n.pt"
# Ultralytics writes a settings file the first time it is imported. Keeping it under storage/
# leaves the user's own global Ultralytics settings alone. (Its default runs/ and weights/
# folders still point at the repo root, so .gitignore covers those.)
ULTRALYTICS_CONFIG_DIR = Path(config.STORAGE_DIR) / "ultralytics"

PERSON_CLASS = 0  # in the COCO dataset YOLO was trained on, class 0 means "person"
BALL_CLASS = 32  # ...and class 32 means "sports ball"
MIN_CONFIDENCE = 0.25  # ignore guesses YOLO is less than 25% sure about
# A ball is tiny and blurry, so YOLO is rarely sure about it. Keep weaker guesses for balls.
BALL_MIN_CONFIDENCE = 0.15
# YOLO looks at a copy this wide. Measured on a real school basketball game: at 640 px it found 77% of
# the players we had marked by hand, at 960 px 92%. A wider copy finds a few more but takes twice as long.
INFERENCE_WIDTH = 960

_model = None
_model_lock = threading.Lock()


def load_model():
    """Load YOLO the first time it is needed, then reuse it (loading takes a couple of seconds)."""
    global _model
    with _model_lock:  # two requests at once must not both load the model
        if _model is None:
            # Must be set before the first ultralytics import; an existing setting still wins.
            os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))
            # Imported here so the server starts fast and tests never need PyTorch.
            from ultralytics import YOLO
            from ultralytics.utils.downloads import attempt_download_asset

            if not WEIGHTS_PATH.exists():
                # Downloads yolo11n.pt (about 5 MB) from Ultralytics straight into storage/models/,
                # never into the repo.
                WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
                attempt_download_asset(WEIGHTS_PATH)
            _model = YOLO(str(WEIGHTS_PATH))
            _turn_off_usage_stats()
    return _model


def _turn_off_usage_stats() -> None:
    # Ultralytics sends anonymous usage stats by default. Game film is private, so switch that
    # off for this process only (the user's global Ultralytics settings are left alone).
    try:
        from ultralytics.utils.events import events

        events.enabled = False
    except (ImportError, AttributeError):
        pass


def shrink_for_inference(frame: np.ndarray, width: int = INFERENCE_WIDTH) -> tuple[np.ndarray, float]:
    """Downscale a frame to `width` pixels wide. Returns the small image and how much it shrank.

    Never upscales: a frame already narrower than `width` is returned as is (scale 1.0).
    """
    height, original_width = frame.shape[:2]
    if original_width <= width:
        return frame, 1.0
    scale = original_width / width
    small = cv2.resize(frame, (width, max(1, round(height / scale))), interpolation=cv2.INTER_AREA)
    return small, scale


def to_boxes(
    raw: np.ndarray, scale: float, width: int, height: int, min_conf: float = MIN_CONFIDENCE
) -> list[dict]:
    """Turn YOLO's rows of [x1, y1, x2, y2, conf] (small-image pixels) into Box dicts.

    Boxes are scaled back to ORIGINAL video pixels, kept inside the frame, sorted left to right
    by their left edge, and numbered 0, 1, 2, ... in that order.
    """
    boxes = []
    # .tolist() turns NumPy numbers into plain Python floats, which JSON understands.
    for x1, y1, x2, y2, conf in np.asarray(raw, dtype=float).reshape(-1, 5).tolist():
        if conf < min_conf:
            continue
        left, right = sorted((min(max(x1 * scale, 0.0), width), min(max(x2 * scale, 0.0), width)))
        top, bottom = sorted((min(max(y1 * scale, 0.0), height), min(max(y2 * scale, 0.0), height)))
        if right - left < 1 or bottom - top < 1:
            continue  # squashed to nothing at the frame edge
        boxes.append(
            {
                "x1": round(left, 1),
                "y1": round(top, 1),
                "x2": round(right, 1),
                "y2": round(bottom, 1),
                "conf": round(conf, 3),
            }
        )
    boxes.sort(key=lambda box: (box["x1"], box["y1"]))
    return [{"id": i, **box} for i, box in enumerate(boxes)]


def _predict(image: np.ndarray) -> np.ndarray:
    """Run YOLO on one BGR image. Returns an (n, 5) array of [x1, y1, x2, y2, conf] rows."""
    model = load_model()
    result = model.predict(
        image,
        imgsz=INFERENCE_WIDTH,  # without this, YOLO shrinks our copy to 640 px by itself
        device="cpu",
        classes=[PERSON_CLASS],
        conf=MIN_CONFIDENCE,
        verbose=False,
    )[0]
    xyxy = result.boxes.xyxy.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy()
    if len(conf) == 0:
        return np.zeros((0, 5))
    return np.column_stack([xyxy, conf])


def detect_people(frame_bgr: np.ndarray) -> list[dict]:
    """Every person YOLO finds in a frame, as Box dicts in the frame's original pixel coordinates."""
    height, width = frame_bgr.shape[:2]
    small, scale = shrink_for_inference(frame_bgr)
    return to_boxes(_predict(small), scale, width, height)


def _predict_people_and_balls(image: np.ndarray) -> np.ndarray:
    """Run YOLO once for people AND balls. Returns an (n, 6) array of [x1, y1, x2, y2, conf, class]."""
    model = load_model()
    result = model.predict(
        image,
        imgsz=INFERENCE_WIDTH,
        device="cpu",
        classes=[PERSON_CLASS, BALL_CLASS],
        conf=BALL_MIN_CONFIDENCE,
        verbose=False,
    )[0]
    if len(result.boxes) == 0:
        return np.zeros((0, 6))
    boxes = result.boxes
    return np.column_stack([boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()])


def detect_people_and_balls(frame_bgr: np.ndarray) -> tuple[list[dict], list[dict]]:
    """(people, balls) in one YOLO run, as Box dicts in the frame's original pixel coordinates.

    Used by the tracking pass, which looks at thousands of frames: one run for both is half the work.
    """
    height, width = frame_bgr.shape[:2]
    small, scale = shrink_for_inference(frame_bgr)
    raw = np.asarray(_predict_people_and_balls(small), dtype=float).reshape(-1, 6)
    people = to_boxes(raw[raw[:, 5] == PERSON_CLASS, :5], scale, width, height, MIN_CONFIDENCE)
    balls = to_boxes(raw[raw[:, 5] == BALL_CLASS, :5], scale, width, height, BALL_MIN_CONFIDENCE)
    return people, balls
