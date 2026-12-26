"""A made-up 30 second game for the Milestone 4 tests, where we KNOW when the highlights happen.

    0-30 s   "you" (red) jog back and forth; three other players stand still
    7-10 s   you accelerate, SPRINT (8-9 s: 3 body heights a second) and slow down
    14-15 s  the crowd roars, but nothing happens to you (sound alone isn't a play)
    19-21 s  the ball is at your feet...
    20-21.5  ...and the crowd roars: the best play of the game
    25-26 s  the camera pans: everyone slides 150 px right (that is NOT you sprinting)

YOLO is never run: the tests write the detections file directly (people + balls, like stage A),
and the video is drawn to match it, with a sound track made by the bundled ffmpeg.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from clipit.detection_pass import save_detections
from clipit.media import ffmpeg_exe
from tests.tracking_fakes import BLUE, GREEN, RED, jersey
from tests.videos import DrawFn, draw_player, make_test_video

SECONDS, FPS, SIZE = 30, 10, (640, 360)
W, H = 40, 100  # every player's box
YOU_ID = 1
# Your speed in pixels per second during each second of the game (you are 100 px tall, so
# 300 px/s = 3 body heights per second). The direction flips every second, so you stay on screen.
SPEEDS = [40, 50, 30, 60, 40, 50, 60, 100, 300, 80, 40, 50, 30, 60, 20,
          50, 40, 60, 30, 20, 20, 20, 50, 40, 60, 30, 50, 40, 60, 30]  # fmt: skip
SPRINT = 8  # the fastest second
BALL = (19.0, 21.0)
LOUD = [(14.0, 15.0), (20.0, 21.5)]
PAN = (25.0, 26.0, 150.0)  # the camera pans 150 px to the right during this second
OTHERS = {2: (30.0, 40.0, BLUE), 3: (250.0, 230.0, GREEN), 4: (420.0, 40.0, jersey({2: 1.0}))}
COLORS = {2: (220, 90, 30), 3: (40, 200, 40), 4: (40, 220, 230)}  # BGR jerseys drawn in the video


def pan_offset(t: float) -> float:
    start, end, distance = PAN
    return distance * min(max((t - start) / (end - start), 0.0), 1.0)


def your_x(t: float) -> float:
    """Your left edge at t (before the camera pan is added)."""
    x = 150.0
    for second, speed in enumerate(SPEEDS):
        if t <= second:
            break
        direction = 1 if second % 2 == 0 else -1
        x += direction * speed * min(t - second, 1.0)
    return x


def boxes_at(t: float) -> dict[int, tuple[float, float, float, float]]:
    """Every player's box at t, by tracker id, as the camera sees it."""
    dx = pan_offset(t)
    boxes = {YOU_ID: (your_x(t) + dx, 150.0, your_x(t) + dx + W, 150.0 + H)}
    for track_id, (x, y, _) in OTHERS.items():
        boxes[track_id] = (x + dx, y, x + dx + W, y + H)
    return boxes


def ball_at(t: float) -> tuple[float, float, float, float]:
    """At your feet during BALL, otherwise far away in the top-right corner."""
    if BALL[0] <= t < BALL[1]:
        x1, _, x2, y2 = boxes_at(t)[YOU_ID]
        return (x2 + 2, y2 - 14, x2 + 14, y2 - 2)
    return (600.0, 10.0, 612.0, 22.0)


def detections() -> dict:
    """What stage A would have saved for this game (see detection_pass.py)."""
    frames = []
    for k in range(SECONDS * FPS):
        t = round(k / FPS, 4)
        hists = {YOU_ID: RED, **{track_id: hist for track_id, (_, _, hist) in OTHERS.items()}}
        people = [
            {"box": list(box), "conf": 0.9, "track_id": track_id, "hist": list(hists[track_id])}
            for track_id, box in boxes_at(t).items()
        ]
        frames.append({"t": t, "people": people, "balls": [{"box": list(ball_at(t)), "conf": 0.4}]})
    return {
        "fps": FPS,
        "sample_fps": FPS,
        "frame_step": 1,
        "width": SIZE[0],
        "height": SIZE[1],
        "frames": frames,
    }


def draw(frame: np.ndarray, index: int, t: float) -> None:
    """DrawFn for make_test_video: the players and the ball where the detections say they are."""
    for track_id, box in boxes_at(t).items():
        draw_player(frame, box, (40, 40, 220) if track_id == YOU_ID else COLORS[track_id])
    x1, y1, x2, y2 = (int(v) for v in ball_at(t))
    cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 6, (0, 120, 255), -1)


def make_game(path: Path, with_audio: bool = True, draw: DrawFn = draw) -> Path:
    """The 30 s game film. With audio: quiet crowd noise, plus loud roars during LOUD."""
    silent = make_test_video(
        path.with_name(f"silent-{path.name}"), SECONDS, FPS, SIZE, draw=draw, use_ffmpeg=True
    )
    if not with_audio:
        return silent.rename(path)
    roars = "+".join(f"between(t,{a},{b})" for a, b in LOUD)
    command = [
        ffmpeg_exe(), "-y", "-v", "error", "-i", str(silent),
        "-f", "lavfi", "-i", f"anoisesrc=d={SECONDS}:c=pink:r=44100:a=0.05:seed=7",
        "-filter_complex", f"[1:a]volume=volume='if({roars},8,1)':eval=frame[a]",
        "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-shortest", str(path),
    ]  # fmt: skip
    subprocess.run(command, check=True)
    silent.unlink()
    return path


def selection() -> dict:
    """The Milestone 2 pick: you, at 2.0 s."""
    x1, y1, x2, y2 = boxes_at(2.0)[YOU_ID]
    return {"t": 2.0, "box": {"id": 0, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": 0.9}}


def prepare(store, video_id: str) -> None:
    """Pretend stage A ran and you picked yourself: write detections.json.gz and selection.json."""
    save_detections(store, video_id, detections())
    store.write_json(f"videos/{video_id}/selection.json", selection())
