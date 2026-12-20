"""Make small fake "game film" videos for tests, so no real footage (or GPU) is ever needed.

Each video is a textured background with colored rectangles moving across it. The background
is deliberately lopsided (darker on the left, a bright corner marker in the top-left) so a test
can tell a mirrored clip from the real thing. Later milestones can draw more (person-like
shapes, inserted fake plays) by passing their own `draw` function.
"""

import subprocess
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from clipit.media import ffmpeg_exe

# A draw function paints onto one frame in place: draw(frame, frame_index, t_seconds).
DrawFn = Callable[[np.ndarray, int, float], None]


def textured_background(width: int, height: int, seed: int = 0) -> np.ndarray:
    """A BGR image that looks different on its left and right sides, and from top to bottom."""
    rng = np.random.default_rng(seed)
    # Brightness ramps up left to right (and a little top to bottom).
    ramp = np.linspace(30, 190, width)[None, :] + np.linspace(0, 40, height)[:, None]
    # Blocky noise survives video compression better than single-pixel noise.
    blocks = rng.integers(0, 50, size=(height // 8 + 1, width // 8 + 1))
    texture = np.kron(blocks, np.ones((8, 8)))[:height, :width]
    image = np.stack([ramp * 0.5 + texture, ramp * 0.8 + texture, ramp * 0.3 + texture], axis=-1)
    image = image.clip(0, 255).astype(np.uint8)
    # A white "L" in the top-left corner: in a mirrored video it would show up top-right.
    size = max(8, min(width, height) // 6)
    cv2.rectangle(image, (8, 8), (8 + size // 4, 8 + size), (255, 255, 255), -1)
    cv2.rectangle(image, (8, 8 + size - size // 4), (8 + size, 8 + size), (255, 255, 255), -1)
    return image


def moving_rectangles(frame: np.ndarray, index: int, t: float) -> None:
    """The default draw function: three colored rectangles sliding across at different speeds."""
    height, width = frame.shape[:2]
    # (BGR color, start x as a fraction of the width, speed in widths per second, y fraction)
    movers = [
        ((0, 0, 255), 0.10, 0.15, 0.30),
        ((255, 0, 0), 0.60, -0.10, 0.55),
        ((0, 255, 255), 0.30, 0.05, 0.75),
    ]
    box_w, box_h = max(4, width // 12), max(6, height // 5)
    for color, start, speed, y_frac in movers:
        x = int(((start + speed * t) % 1.0) * (width - box_w))
        y = int(y_frac * (height - box_h))
        cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), color, -1)


def make_test_video(
    path: Path | str,
    seconds: float = 4,
    fps: float = 10,
    size: tuple[int, int] = (640, 360),
    seed: int = 0,
    draw: DrawFn | None = moving_rectangles,
    use_ffmpeg: bool = False,
) -> Path:
    """Write a small MP4 and return its path.

    size is (width, height). fps may be fractional, like 30000 / 1001 (the "29.97 fps" phones
    record at). Pass draw=None for a still background, or your own DrawFn to paint
    something else. use_ffmpeg=True forces H.264 via the bundled ffmpeg (browser-playable);
    otherwise OpenCV's "mp4v" writer is tried first and ffmpeg is the fallback.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    background = textured_background(width, height, seed)
    frame_count = max(1, round(seconds * fps))

    def render(index: int) -> np.ndarray:
        frame = background.copy()
        if draw is not None:
            draw(frame, index, index / fps)
        return frame

    if use_ffmpeg or not _write_with_opencv(path, render, frame_count, fps, size):
        _write_with_ffmpeg(path, render, frame_count, fps, size)
    return path


def _write_with_opencv(path: Path, render, frame_count: int, fps: float, size: tuple[int, int]) -> bool:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        return False
    for index in range(frame_count):
        writer.write(render(index))
    writer.release()
    # Double-check OpenCV can read back what it wrote; some builds silently write nothing.
    cap = cv2.VideoCapture(str(path))
    readable = cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0
    cap.release()
    return readable


def _write_with_ffmpeg(path: Path, render, frame_count: int, fps: float, size: tuple[int, int]) -> None:
    width, height = size
    # ffmpeg wants the exact rate as a fraction: 29.97 fps is really 30000/1001.
    rate = Fraction(fps).limit_denominator(1001)
    command = [
        ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{rate}", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]  # fmt: skip
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    for index in range(frame_count):
        process.stdin.write(render(index).tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg could not write {path}")


# --- A fake game for the tracking tests (Milestone 3) ---
#
# Four "players" (rectangles with a head, a jersey and dark legs) on the lopsided background:
#   you       red jersey: the athlete we follow
#   rival     blue jersey: runs straight through "you" at about t = 4.2 s (they cross paths)
#   ref       yellow jersey: wanders around the top of the picture
#   teammate  red jersey, like "you": stands far away in the bottom right (same colors, wrong person!)
# From 6.0 to 7.0 s "you" is hidden (as if behind a referee), and at 9.0 s the camera jumps
# (everyone moves 90 px right and 20 px up at once, like a camera cut).

PLAYER_W, PLAYER_H = 40, 100
JERSEYS = {"you": (40, 40, 220), "rival": (220, 90, 30), "ref": (40, 220, 230), "teammate": (40, 40, 220)}
SKIN, LEGS = (120, 160, 210), (45, 40, 40)
HIDDEN = (6.0, 7.0)  # "you" is out of sight for this second
CUT_AT, CUT_SHIFT = 9.0, (90, -20)
GAME_SECONDS, GAME_FPS = 12, 20


def game_boxes(t: float) -> dict[str, tuple[float, float, float, float]]:
    """Where every VISIBLE player is at t seconds, as (x1, y1, x2, y2) boxes."""
    corners = {
        "you": (60 + 50 * t if t < 5 else 310 + 10 * (t - 5), 150),
        "rival": (480 - 50 * t if t < 5 else 230 - 20 * (t - 5), 140),
        "ref": (150 + 30 * np.sin(t), 30),
        "teammate": (470 + 10 * np.sin(2 * t), 245),
    }
    if HIDDEN[0] <= t < HIDDEN[1]:
        del corners["you"]
    dx, dy = CUT_SHIFT if t >= CUT_AT else (0, 0)
    return {
        name: (float(int(x + dx)), float(y + dy), float(int(x + dx) + PLAYER_W), float(y + dy + PLAYER_H))
        for name, (x, y) in corners.items()
    }


def ball_box(t: float) -> tuple[float, float, float, float] | None:
    """A ball at the feet of "you" for the first 5 seconds."""
    you = game_boxes(t).get("you")
    if you is None or t >= 5:
        return None
    return (you[2] + 4, you[3] - 12, you[2] + 16, you[3])


def draw_player(frame: np.ndarray, box, jersey: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    height = y2 - y1
    cv2.rectangle(frame, (x1 + 12, y1), (x2 - 12, y1 + int(0.15 * height)), SKIN, -1)  # head
    cv2.rectangle(frame, (x1, y1 + int(0.15 * height)), (x2, y1 + int(0.60 * height)), jersey, -1)  # jersey
    cv2.rectangle(frame, (x1 + 4, y1 + int(0.60 * height)), (x2 - 4, y2), LEGS, -1)  # legs


def draw_game(frame: np.ndarray, index: int, t: float) -> None:
    """DrawFn for make_test_video. The rival is drawn last, so they pass IN FRONT of "you"."""
    boxes = game_boxes(t)
    for name in ("teammate", "ref", "you", "rival"):
        if name in boxes:
            draw_player(frame, boxes[name], JERSEYS[name])
    ball = ball_box(t)
    if ball is not None:
        center = (int((ball[0] + ball[2]) / 2), int((ball[1] + ball[3]) / 2))
        cv2.circle(frame, center, 6, (0, 120, 255), -1)


def make_game_video(path: Path | str) -> Path:
    """12 s at 20 fps, 640x360: the detection pass looks at every 2nd frame (10 fps)."""
    return make_test_video(path, seconds=GAME_SECONDS, fps=GAME_FPS, size=(640, 360), draw=draw_game)
