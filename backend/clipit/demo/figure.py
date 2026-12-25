"""Draw one soccer player as a jointed paper doll: thighs, shins, arms, a jersey with a number.

Why not simple rectangles? The demo runs the real YOLO model, and YOLO only reports things that
really look like people. Knees and elbows that bend are what makes it sure (0.8 to 0.9 confidence).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from ..overlays import font

Color = tuple[int, int, int]
Point = tuple[float, float]

HEIGHT = 240  # every picture is drawn this tall, then shrunk to the size the player has in the film
SMOOTH = 3  # draw 3x too big and shrink: that gives smooth edges
STEPS = 16  # pictures per running cycle (left step + right step)
EFFORTS = 4  # standing, walking, jogging, sprinting
HIP_X = 0.46  # where the hip is across the picture, so the film knows which point to put on the path
SOCKS: Color = (235, 235, 235)
SHOES: Color = (25, 25, 30)
FAR_SIDE = 0.72  # the arm and leg on the far side are a bit darker, so the two don't blur together


@dataclass(frozen=True)
class Kit:
    """What a player looks like."""

    number: str
    jersey: Color
    shorts: Color
    skin: Color
    hair: Color


def _shade(color: Color, amount: float) -> Color:
    red, green, blue = (min(255, round(part * amount)) for part in color)
    return red, green, blue


def _from(start: Point, angle: float, length: float) -> Point:
    """The other end of a bone that starts at `start`. Angle 0 hangs straight down, positive = forward."""
    return start[0] + math.sin(angle) * length, start[1] + math.cos(angle) * length


class _Doll:
    """One pose. Sizes are fractions of the body height, the way artists learn to draw people."""

    def __init__(self, kit: Kit, stride: float, effort: float, mirror_number: bool) -> None:
        self.kit, self.stride, self.effort, self.mirror_number = kit, stride, effort, mirror_number
        self.h = HEIGHT * SMOOTH
        self.image = Image.new("RGBA", (round(self.h * 0.92), round(self.h * 1.03)), (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.image)
        self.lean = 0.05 + 0.20 * effort  # sprinters lean forward
        self.hip = (self.image.width * HIP_X, self.h * 0.53)
        self.neck = _from(self.hip, math.pi - self.lean, self.h * 0.34)

    def bone(self, start: Point, end: Point, width: float, color: Color) -> None:
        """A thick line with round ends."""
        width *= self.h
        self.draw.line([start, end], fill=color, width=round(width))
        for x, y in (start, end):
            self.draw.ellipse((x - width / 2, y - width / 2, x + width / 2, y + width / 2), fill=color)

    def leg(self, phase: float, light: float) -> None:
        thigh = math.sin(phase) * (0.12 + 0.75 * self.effort)
        # The knee folds while the leg swings forward, and is nearly straight when the foot lands.
        fold = 0.10 + 1.25 * self.effort * max(0.0, math.cos(phase + 0.5))
        knee = _from(self.hip, thigh, self.h * 0.23)
        ankle = _from(knee, thigh - fold, self.h * 0.22)
        toe = _from(ankle, thigh - fold + math.pi / 2, self.h * 0.055)
        self.bone(self.hip, knee, 0.088, _shade(self.kit.skin, light))
        self.bone(knee, ankle, 0.060, _shade(SOCKS, light))
        self.bone(ankle, toe, 0.042, _shade(SHOES, light))
        self.bone(self.hip, _from(self.hip, thigh, self.h * 0.13), 0.115, _shade(self.kit.shorts, light))

    def arm(self, phase: float, light: float) -> None:
        shoulder = (self.neck[0], self.neck[1] + self.h * 0.035)
        upper = math.sin(phase) * (0.15 + 0.7 * self.effort)
        elbow = _from(shoulder, upper, self.h * 0.15)
        hand = _from(elbow, upper + 0.25 + 1.2 * self.effort, self.h * 0.14)  # runners bend their elbows
        self.bone(shoulder, elbow, 0.046, _shade(self.kit.skin, light))
        self.bone(elbow, hand, 0.038, _shade(self.kit.skin, light))
        self.bone(shoulder, _from(shoulder, upper, self.h * 0.075), 0.066, _shade(self.kit.jersey, light))

    def body(self) -> None:
        chest = (self.neck[0], self.neck[1] + self.h * 0.045)
        self.bone(chest, self.hip, 0.150, self.kit.jersey)
        self.bone(self.hip, (self.hip[0], self.hip[1] + self.h * 0.02), 0.150, self.kit.shorts)
        side = round(self.h * 0.2)
        number = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        letters = font(round(self.h * 0.10), bold=True)
        middle = (side / 2, side / 2)
        ImageDraw.Draw(number).text(middle, self.kit.number, font=letters, fill="white", anchor="mm")
        if self.mirror_number:
            number = number.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        number = number.rotate(-math.degrees(self.lean))
        x, y = (chest[0] + self.hip[0]) / 2, (chest[1] + self.hip[1]) / 2 - self.h * 0.02
        self.image.alpha_composite(number, (round(x - side / 2), round(y - side / 2)))

    def head(self) -> None:
        self.bone(self.neck, (self.neck[0], self.neck[1] - self.h * 0.05), 0.05, _shade(self.kit.skin, 0.85))
        x, y = self.neck[0] + self.h * 0.022, self.neck[1] - self.h * 0.085
        wide, tall = self.h * 0.050, self.h * 0.062
        self.draw.ellipse((x - wide, y - tall, x + wide, y + tall), fill=self.kit.skin)
        self.draw.pieslice(
            (x - wide * 1.1, y - tall * 1.1, x + wide, y + tall * 0.9), 150, 330, fill=self.kit.hair
        )


@lru_cache(maxsize=2048)
def picture(kit: Kit, step: int, effort: int, facing_left: bool = False) -> np.ndarray:
    """A player as BGRA pixels. step: 0 to STEPS - 1. effort: 0 to EFFORTS - 1.

    There are only 128 pictures per player and each one is remembered, so a film with thousands of
    frames doesn't draw the same leg again and again.
    """
    stride = 2 * math.pi * step / STEPS
    # Facing left is the same drawing flipped over, so its number is written backwards first.
    doll = _Doll(kit, stride, effort / (EFFORTS - 1), mirror_number=facing_left)
    # From far to near. Opposite arm and leg swing together, like in real running.
    doll.arm(stride, FAR_SIDE)
    doll.leg(stride + math.pi, FAR_SIDE)
    doll.leg(stride, 1.0)
    doll.body()
    doll.head()
    doll.arm(stride + math.pi, 1.0)
    small = doll.image.resize((doll.image.width // SMOOTH, doll.image.height // SMOOTH), Image.LANCZOS)
    if facing_left:
        small = small.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return np.array(small)[:, :, [2, 1, 0, 3]]  # OpenCV wants blue first
