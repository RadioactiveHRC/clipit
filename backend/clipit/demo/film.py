"""Draw a story as a game film: the pitch, the players, the ball and a scoreboard, frame by frame."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..media import ffmpeg_exe
from ..overlays import font
from ..reel_render import VIDEO_SETTINGS
from . import figure
from .sound import save_sound
from .story import FPS, HEIGHT, PITCH_WIDTH, WIDTH, Motion, Staged, Story, stage

GRASS_TOP = 300  # the stands are above this line, the grass below
LINE = (235, 235, 235)
GOAL_X = 3060


@lru_cache(maxsize=1)
def pitch() -> np.ndarray:
    """The whole pitch with the crowd behind it. The camera only ever shows a 1280 px wide part."""
    rng = np.random.default_rng(3)
    image = np.zeros((HEIGHT, PITCH_WIDTH, 3), np.uint8)
    image[:GRASS_TOP] = (70, 62, 58)
    for row, y in enumerate(range(30, GRASS_TOP - 50, 26)):  # the crowd: a head and shoulders per seat
        for x in range(10 + row % 2 * 11, PITCH_WIDTH, 22):
            if rng.random() < 0.85:
                shirt = tuple(int(c) for c in rng.integers(60, 230, 3))
                cv2.ellipse(image, (x, y + 16), (9, 9), 0, 180, 360, shirt, -1, cv2.LINE_AA)
                cv2.circle(image, (x, y + 3), 5, (120, 150, 190), -1, cv2.LINE_AA)
    for n, x in enumerate(range(0, PITCH_WIDTH, 220)):  # advertising boards, all with made-up names
        board = [(120, 60, 20), (40, 110, 30), (30, 40, 140), (90, 90, 90)][n % 4]
        cv2.rectangle(image, (x, GRASS_TOP - 48), (x + 216, GRASS_TOP - 6), board, -1)
        words = ["CLIPIT DEMO", "GO TEAM", "DRAWN BY CODE", "PLAY FAIR"][n % 4]
        cv2.putText(image, words, (x + 16, GRASS_TOP - 20), 0, 0.7, LINE, 2, cv2.LINE_AA)
    for n, x in enumerate(range(0, PITCH_WIDTH, 150)):  # mowing stripes
        image[GRASS_TOP:, x : x + 150] = (52, 138, 58) if n % 2 else (44, 122, 50)
    grain = rng.normal(0, 5, image[GRASS_TOP:].shape)
    image[GRASS_TOP:] = np.clip(image[GRASS_TOP:] + grain, 0, 255).astype(np.uint8)
    middle = PITCH_WIDTH // 2
    cv2.line(image, (0, 335), (PITCH_WIDTH, 335), LINE, 4, cv2.LINE_AA)  # far touchline
    cv2.line(image, (middle + 40, 335), (middle - 60, HEIGHT), LINE, 5, cv2.LINE_AA)  # halfway line
    cv2.ellipse(image, (middle, 510), (260, 95), 0, 0, 360, LINE, 5, cv2.LINE_AA)
    for sign, end in ((1, 0), (-1, PITCH_WIDTH)):  # both penalty areas and goal lines
        corners = [(end + sign * x, y) for x, y in ((250, 335), (190, HEIGHT), (640, 410), (560, 650))]
        cv2.line(image, corners[0], corners[1], LINE, 5, cv2.LINE_AA)
        box = np.array([(end + sign * 243, 410), corners[2], corners[3], (end + sign * 200, 650)])
        cv2.polylines(image, [box], False, LINE, 5, cv2.LINE_AA)
    _draw_goal(image)
    return image


def _draw_goal(image: np.ndarray) -> None:
    far_post, near_post = (GOAL_X, 430), (GOAL_X - 30, 600)
    tall = 150
    for step in range(0, 11):  # the net
        u = step / 10
        x, y = GOAL_X - 30 * u, 430 + 170 * u
        cv2.line(image, (round(x), round(y - tall)), (round(x + 110), round(y - 20)), (190, 190, 190), 1)
        side = round(110 * u)
        top = round(430 - tall + (tall - 20) * u)
        cv2.line(image, (GOAL_X + side, top), (GOAL_X - 30 + side, top + 170), (190, 190, 190), 1)
    for x, y in (far_post, near_post):
        cv2.line(image, (x, y), (x, y - tall), (250, 250, 250), 8, cv2.LINE_AA)
    cv2.line(image, (GOAL_X, 430 - tall), (GOAL_X - 30, 600 - tall), (250, 250, 250), 8, cv2.LINE_AA)


def paste(frame: np.ndarray, picture: np.ndarray, left: int, top: int) -> None:
    """Put a see-through (BGRA) picture on the frame. Parts outside the frame are cut off."""
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(frame.shape[1], left + picture.shape[1]), min(frame.shape[0], top + picture.shape[0])
    if x1 >= x2 or y1 >= y2:
        return
    part = picture[y1 - top : y2 - top, x1 - left : x2 - left].astype(np.float32)
    solid = part[:, :, 3:] / 255
    frame[y1:y2, x1:x2] = part[:, :, :3] * solid + frame[y1:y2, x1:x2] * (1 - solid)


def pose(kit: figure.Kit, who: Motion, n: int, camera: float) -> tuple[np.ndarray, int, int]:
    """The player's picture in this frame, at the right size, and where its left and top edges go."""
    step = int(who.steps[n] * figure.STEPS) % figure.STEPS
    effort = round(who.effort[n] * (figure.EFFORTS - 1))
    left = bool(who.facing[n] < 0)
    picture = figure.picture(kit, step, effort, left)
    scale = who.height[n] / figure.HEIGHT
    size = (max(1, round(picture.shape[1] * scale)), max(1, round(picture.shape[0] * scale)))
    hip = 1 - figure.HIP_X if left else figure.HIP_X
    picture = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
    return picture, round(who.x[n] - camera - size[0] * hip), round(who.y[n] - size[1])


def _draw_player(frame: np.ndarray, kit: figure.Kit, who: Motion, n: int, camera: float) -> None:
    x, y = who.x[n] - camera, who.y[n]
    shadow = (round(x), round(y)), (round(who.height[n] * 0.2), round(who.height[n] * 0.04))
    cv2.ellipse(frame, *shadow, 0, 0, 360, (36, 92, 40), -1, cv2.LINE_AA)
    paste(frame, *pose(kit, who, n, camera))


def _draw_ball(frame: np.ndarray, x: float, y: float, size: float) -> None:
    middle, radius = (round(x), round(y - size / 2)), max(2, round(size / 2))
    cv2.circle(frame, middle, radius, (245, 245, 245), -1, cv2.LINE_AA)
    cv2.circle(frame, middle, radius, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.circle(frame, middle, max(1, radius // 3), (30, 30, 30), -1, cv2.LINE_AA)


@lru_cache(maxsize=256)
def _scoreboard(score: str, clock: int) -> np.ndarray:
    """RED 0 - 0 BLUE 11:20. The clock lets people see that two videos show the same moment."""
    image = Image.new("RGBA", (330, 44), (15, 20, 40, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 8, 44), fill=(200, 30, 45))
    draw.rectangle((222, 0, 230, 44), fill=(35, 70, 190))
    draw.text((20, 22), f"RED  {score}  BLUE", font=font(20, bold=True), fill="white", anchor="lm")
    draw.text((280, 22), f"{clock // 60}:{clock % 60:02d}", font=font(20), fill="white", anchor="mm")
    return np.array(image)[:, :, [2, 1, 0, 3]]


def draw_frame(staged: Staged, n: int) -> np.ndarray:
    story, camera = staged.story, staged.camera[n]
    left = round(camera)
    frame = pitch()[:, left : left + WIDTH].copy()
    # Whoever is closer to the camera is drawn later, on top of the others.
    for name in sorted(staged.actors, key=lambda name: staged.actors[name].y[n]):
        _draw_player(frame, story.actors[name].kit, staged.actors[name], n, left)
    x, y, size = staged.ball[n]
    _draw_ball(frame, x - left, y, size)
    second = n / FPS
    score = [text for start, text in story.score if start <= second][-1]
    paste(frame, _scoreboard(score, story.clock_start + int(second)), 24, 24)
    return frame


def draw_film(story: Story, out: Path, progress: Callable[[float], None] | None = None) -> None:
    """Draw every frame and hand it straight to ffmpeg, so the film never has to fit in memory."""
    staged = stage(story)
    sound = out.with_suffix(".wav")
    save_sound(story, sound)
    command = [
        ffmpeg_exe(), "-nostdin", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0",
        "-i", str(sound), "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        *VIDEO_SETTINGS, "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(out),
    ]  # fmt: skip
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
            for n in range(staged.frames):
                ffmpeg.stdin.write(draw_frame(staged, n).tobytes())
                if progress and n % FPS == 0:
                    progress(n / staged.frames)
        if ffmpeg.returncode != 0:
            raise RuntimeError("ffmpeg couldn't save the demo film.")
    finally:
        sound.unlink(missing_ok=True)
