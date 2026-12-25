"""The story of the demo game: who is where at every second, and what the ball, camera and crowd do.

A story is only numbers. film.py draws it and sound.py plays it. The tests read the same numbers, so
they know where every player REALLY was and can check what the tracker says.

Places are in "pitch pixels": x runs along the pitch (0 to PITCH_WIDTH) and y is where the feet are
in the picture (bigger = closer to the camera).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .figure import Kit

FPS = 30
WIDTH, HEIGHT = 1280, 720
PITCH_WIDTH = 3300
YOU = "you"

RED, BLUE = (200, 30, 45), (35, 70, 190)
WHITE, NAVY = (240, 240, 240), (20, 30, 70)
CYCLE_LENGTH = 1.7  # two steps (left + right) cover about this many body heights
SPRINT_SPEED = 2.6  # body heights per second that look like a full sprint


@dataclass(frozen=True)
class Actor:
    kit: Kit
    path: tuple[tuple[float, float, float], ...]  # (second, x, y): where they are at key moments


@dataclass(frozen=True)
class Story:
    seconds: float
    actors: dict[str, Actor]
    # Who has the ball: (second, name). Or (second, x, y) for a spot on the pitch, like inside the goal.
    ball: tuple[tuple, ...]
    cheers: tuple[tuple[float, float], ...] = ()  # (second, how loud: 0 to 1)
    whistles: tuple[float, ...] = ()
    score: tuple[tuple[float, str], ...] = ((0.0, "0 - 0"),)  # what the scoreboard shows from this second on
    clock_start: int = 0  # the scoreboard clock at the first frame, in seconds


@dataclass
class Motion:
    """One actor's whole game, one number per film frame."""

    x: np.ndarray
    y: np.ndarray
    height: np.ndarray  # how tall they look: people closer to the camera are bigger
    effort: np.ndarray  # 0 = standing, 1 = sprinting
    steps: np.ndarray  # running cycles done so far (moves the legs)
    facing: np.ndarray  # 1 = right, -1 = left


@dataclass
class Staged:
    """A story worked out frame by frame, ready to be drawn."""

    story: Story
    actors: dict[str, Motion] = field(default_factory=dict)
    ball: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # x, y, size
    camera: np.ndarray = field(default_factory=lambda: np.zeros(0))  # x of the picture's left edge

    @property
    def frames(self) -> int:
        return len(self.camera)

    def box(self, name: str, frame: int) -> tuple[float, float, float, float]:
        """Where this player is in the picture: (left, top, right, bottom)."""
        who = self.actors[name]
        x, y, tall = who.x[frame] - self.camera[frame], who.y[frame], who.height[frame]
        return x - tall * 0.2, y - tall, x + tall * 0.2, y


def smooth_curve(key_times: list[float], values: list[float], times: np.ndarray) -> np.ndarray:
    """A curve through the key moments with no sudden stops, and that never swings past a key point.

    Each piece is a cubic (a "Hermite spline"). At a key point the slope is an average of the slopes
    before and after it, or 0 if the direction turns around there: that is where a real player stops too.
    """
    t, v = np.asarray(key_times, float), np.asarray(values, float)
    slopes = np.diff(v) / np.diff(t)
    turn = np.zeros(len(v))
    for i in range(1, len(v) - 1):
        before, after = slopes[i - 1], slopes[i]
        if before * after > 0:
            turn[i] = 2 * before * after / (before + after)
    i = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(t) - 2)
    length = t[i + 1] - t[i]
    u = np.clip((times - t[i]) / length, 0, 1)
    return (
        v[i] * (1 + 2 * u) * (1 - u) ** 2
        + turn[i] * length * u * (1 - u) ** 2
        + v[i + 1] * u**2 * (3 - 2 * u)
        + turn[i + 1] * length * u**2 * (u - 1)
    )


def body_height(y: np.ndarray) -> np.ndarray:
    return 110 + (y - 360) * 0.33


def _move(actor: Actor, times: np.ndarray) -> Motion:
    keys = [key[0] for key in actor.path]
    x = smooth_curve(keys, [key[1] for key in actor.path], times)
    y = smooth_curve(keys, [key[2] for key in actor.path], times)
    height = body_height(y)
    dx, dy = np.gradient(x) * FPS, np.gradient(y) * FPS
    speed = np.hypot(dx, dy) / height  # in body heights per second
    facing = np.ones(len(x))
    for n in range(len(x)):  # keep looking the same way while (almost) standing still
        facing[n] = math.copysign(1, dx[n]) if abs(dx[n]) > 15 else facing[max(0, n - 1)]
    effort = np.clip(speed / SPRINT_SPEED, 0, 1)
    steps = np.cumsum(speed) / FPS / CYCLE_LENGTH
    return Motion(x, y, height, effort, steps, facing)


def _at_feet(who: Motion, n: int) -> tuple[float, float, float]:
    return who.x[n] + who.facing[n] * who.height[n] * 0.24, who.y[n] + 2, who.height[n] * 0.15


def _roll_ball(story: Story, actors: dict[str, Motion], times: np.ndarray) -> np.ndarray:
    """The ball is at somebody's feet, lying on a spot, or on its way between the two."""

    def place(key: tuple, n: int) -> tuple[float, float, float]:
        if isinstance(key[1], str):
            return _at_feet(actors[key[1]], n)
        return key[1], key[2], float(body_height(np.float64(key[2]))) * 0.15

    keys = story.ball
    rows = []
    for n, t in enumerate(times):
        i = max(0, sum(key[0] <= t for key in keys) - 1)
        x, y, size = place(keys[i], n)
        if i + 1 < len(keys) and keys[i][1:] != keys[i + 1][1:]:  # a pass or a shot
            u = (t - keys[i][0]) / (keys[i + 1][0] - keys[i][0])
            to_x, to_y, to_size = place(keys[i + 1], n)
            lift = math.sin(math.pi * u) * min(70, abs(to_x - x) * 0.12)  # it flies in a small arc
            x, y, size = x + (to_x - x) * u, y + (to_y - y) * u - lift, size + (to_size - size) * u
        rows.append((x, y, size))
    return np.array(rows)


def _follow_with_camera(ball_x: np.ndarray, your_x: np.ndarray) -> np.ndarray:
    """The camera operator keeps the ball and you in view, a little behind the action and never jerky."""
    target = np.clip((ball_x + your_x) / 2 - WIDTH / 2, 0, PITCH_WIDTH - WIDTH)
    window = np.hanning(2 * FPS + 1)  # a 2 second weighted average
    padded = np.pad(target, FPS, mode="edge")
    return np.convolve(padded, window / window.sum(), mode="valid")


def stage(story: Story) -> Staged:
    """Work out where everyone and everything is in every frame."""
    times = np.arange(round(story.seconds * FPS)) / FPS
    actors = {name: _move(actor, times) for name, actor in story.actors.items()}
    ball = _roll_ball(story, actors, times)
    return Staged(story, actors, ball, _follow_with_camera(ball[:, 0], actors[YOU].x))


# --- The game ---

KITS = {
    YOU: Kit("10", RED, WHITE, (150, 100, 70), (30, 22, 20)),
    "red 7": Kit("7", RED, WHITE, (225, 180, 150), (120, 75, 40)),
    "red 4": Kit("4", RED, WHITE, (110, 72, 50), (20, 16, 16)),
    "blue 5": Kit("5", BLUE, NAVY, (230, 188, 160), (190, 150, 90)),
    "blue 9": Kit("9", BLUE, NAVY, (120, 80, 56), (20, 16, 16)),
    "blue 2": Kit("2", BLUE, NAVY, (205, 155, 120), (40, 28, 24)),
    "keeper": Kit("1", (235, 190, 40), (40, 40, 40), (215, 170, 140), (60, 40, 30)),
}

# What happens to you (red number 10):
#   8-10 s  blue 5 runs in front of you, so the tracker loses sight of you for a moment
#  14-17 s  you sprint down the wing with the ball
#  36-40 s  you steal the ball, dribble and score
#  57-61 s  you chase number 9 back across the whole pitch and win the ball
# Red 4 and red 7 always keep their distance from you. Two people in the same jersey who cross can swap
# places for the tracker (see "Honest limits" in the README), and then somebody has to tap to fix it.
GAME = Story(
    seconds=75.0,
    actors={
        YOU: Actor(KITS[YOU], (
            (0, 900, 560), (6, 1000, 545), (11, 1120, 530), (13.8, 1200, 520), (17, 2480, 480),
            (22, 2600, 520), (30, 2050, 590), (35.5, 1900, 610), (39.4, 2830, 540), (44, 2750, 590),
            (52, 2150, 610), (57, 1750, 560), (60.6, 480, 520), (66, 560, 550), (75, 900, 570),
        )),
        "red 7": Actor(KITS["red 7"], (
            (0, 1500, 420), (6, 1700, 415), (13, 2000, 410), (17, 2850, 400), (22, 2950, 410),
            (30, 2450, 420), (35.5, 2520, 415), (40, 3010, 410), (52, 2500, 420), (61, 1550, 400),
            (75, 1450, 430),
        )),
        "red 4": Actor(KITS["red 4"], (
            (0, 500, 670), (13, 850, 680), (18, 1650, 670), (30, 1450, 685), (40, 1900, 680),
            (52, 1000, 680), (57, 500, 675), (61, 120, 675), (75, 300, 680),
        )),
        "blue 5": Actor(KITS["blue 5"], (
            (0, 1350, 610), (7, 1180, 605), (10.5, 940, 600), (13.5, 1050, 610), (17.5, 2200, 570),
            (24, 2350, 480), (30, 2300, 500), (35, 2060, 560), (39.4, 2640, 620), (52, 2000, 500),
            (60, 1150, 520), (75, 1200, 500),
        )),
        "blue 9": Actor(KITS["blue 9"], (
            (0, 1700, 470), (13, 1450, 445), (18, 1950, 440), (30, 1750, 450), (40, 2000, 455),
            (50, 1700, 480), (56.5, 1600, 490), (60.4, 330, 490), (66, 350, 470), (75, 700, 470),
        )),
        "blue 2": Actor(KITS["blue 2"], (
            (0, 2050, 640), (13, 2250, 630), (18, 2750, 600), (30, 2650, 440), (40, 2960, 640),
            (52, 2400, 430), (61, 1500, 450), (75, 1700, 440),
        )),
        "keeper": Actor(KITS["keeper"], (
            (0, 3020, 520), (15, 3000, 535), (20, 3010, 505), (38, 2990, 530), (40, 3030, 480),
            (75, 3020, 520),
        )),
    },
    ball=(
        (0, "blue 9"), (4, "blue 9"), (5, "blue 2"), (10, "blue 2"), (11.2, "red 4"), (12.8, "red 4"),
        (13.8, YOU), (17.4, YOU), (18.4, "red 7"), (23, "red 7"), (24, "blue 5"), (35, "blue 5"),
        (35.8, YOU), (39.2, YOU), (39.9, 3120, 560), (43, 3120, 560), (44.5, "keeper"), (46, "keeper"),
        (48, "blue 9"), (60.3, "blue 9"), (60.7, YOU), (66, YOU), (67.2, "red 7"), (75, "red 7"),
    ),
    cheers=((16.6, 0.6), (40.0, 1.0), (60.8, 0.7)),
    whistles=(0.4, 41.5),
    score=((0.0, "0 - 0"), (40.0, "1 - 0")),
    clock_start=11 * 60 + 20,
)  # fmt: skip

# A goal that never happened in GAME. samples.py puts it into a copy of the demo reel, the way somebody
# might add a made-up play, so you can watch "Check a reel" point at it. The scoreboard is no clue: its clock
# fits between the first two clips, and the clip ends before the score would change.
ADDED_PLAY = Story(
    seconds=4.0,
    actors={
        YOU: Actor(KITS[YOU], ((0, 2150, 620), (2.4, 2860, 580), (4, 2930, 590))),
        "blue 5": Actor(KITS["blue 5"], ((0, 2420, 560), (2.4, 2600, 520), (4, 2700, 520))),
        "blue 2": Actor(KITS["blue 2"], ((0, 2700, 660), (2.4, 2650, 680), (4, 2700, 680))),
        "keeper": Actor(KITS["keeper"], ((0, 3000, 520), (2.4, 3010, 560), (4, 3010, 560))),
    },
    ball=((0, YOU), (2.3, YOU), (2.9, 3110, 470), (4, 3110, 470)),
    cheers=((2.9, 1.0),),
    clock_start=11 * 60 + 45,
)
