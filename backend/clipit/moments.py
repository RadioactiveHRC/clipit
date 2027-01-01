"""Is it the right MOMENT of the game? A second look, at tiny pictures, for what the phash can't see.

A phash (fingerprint.py) only keeps the broad light and dark patterns. When the camera stands still, those are
the floor and the walls, and they look the same all game long. So a second swapped for another second of the
same film could pass. What does tell two moments apart is where the players are. That's why the signed record
also has a tiny picture of every clip, 16 x 16 gray squares, every tenth of a second.

An honest copy can be brighter or blurrier, or have a logo on it. So we first subtract every picture's own
brightness (an app may keep adjusting it), and then the average difference between the copy and the signed
clip, because a logo or blur changes every frame in about the same way. What is left is what MOVED. Then we
ask two things about every frame. Does it look more like another moment of its clip than like the moment it
should be? Or is it as far off as any random moment of the clip would be, while the rest of the copy fits
well? If nothing moves, every moment looks the same, and then we don't say anything.

Only numbers in, numbers out: no files and no video in here.
"""

from __future__ import annotations

import base64
import binascii
import math
from fractions import Fraction

import cv2
import numpy as np

from .fingerprint import Mask, mask_box

PICTURE_SIZE = 16  # squares across and down
PICTURES_A_SECOND = 10

NEAR_SECONDS = 0.15  # a picture this close in time counts as the right moment...
FAR_SECONDS = 0.35  # ...and one at least this much further away as another moment

# How far off is too far? The yardstick is the clip itself: how far its own moments usually are from each
# other. (1 = a frame of the copy is as far from the right moment as a random moment of the clip would be.)
SUSPICIOUS = 0.4
AS_FAR_AS_RANDOM = 0.7
WORSE_THAN_THE_REST = 3.0  # this many times as far off as the copy's usual frame
MUCH_CLOSER = 0.9  # another moment fits better if it's at most this times as far off as the right one
NOTHING_MOVED = 1.5  # two moments that differ by less than this (gray levels of 255) look the same to us
AT_ONCE = 1000  # compare this many pictures at a time, so a long clip doesn't fill the memory


def frames_apart(rate: Fraction | float) -> int:
    """Every how many frames of a clip a tiny picture is signed: the closest to a tenth of a second."""
    return max(1, math.ceil(Fraction(rate) / PICTURES_A_SECOND - Fraction(1, 2)))


def tiny_picture(small: np.ndarray) -> np.ndarray:
    """16 x 16 gray squares, from the 64 x 64 ones the phash is made of (fingerprint.shrink)."""
    return cv2.resize(small, (PICTURE_SIZE, PICTURE_SIZE), interpolation=cv2.INTER_AREA)


def pictures_text(pictures: np.ndarray | list[np.ndarray]) -> str:
    """Tiny pictures as base64 text, one after the other (how the signed record stores a clip's)."""
    return base64.b64encode(np.stack(pictures).astype(np.uint8).tobytes()).decode("ascii")


def pictures_from_text(text: str) -> np.ndarray:
    """The pictures back from their text. Raises ValueError for anything else."""
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, TypeError) as exc:
        raise ValueError("Tiny pictures are base64 text.") from exc
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, PICTURE_SIZE, PICTURE_SIZE)


def visible_squares(pictures: np.ndarray, mask: Mask) -> np.ndarray:
    """One row of numbers per picture, without the squares the badge touches (the film has no badge)."""
    x1, y1, x2, y2 = mask_box((PICTURE_SIZE, PICTURE_SIZE), mask)
    visible = np.ones((PICTURE_SIZE, PICTURE_SIZE), dtype=bool)
    visible[y1:y2, x1:x2] = False
    return pictures[:, visible].astype(np.float32)


def distances(seen: np.ndarray, signed: np.ndarray) -> np.ndarray:
    """How far off every seen picture is from every signed one: the usual difference, in gray levels."""
    # (a - b) squared = a squared + b squared - 2ab, which is much faster than subtracting every pair.
    squares = (seen**2).sum(axis=1)[:, None] + (signed**2).sum(axis=1)[None] - 2 * seen @ signed.T
    return np.sqrt(np.maximum(squares, 0) / seen.shape[1])


def without_brightness(pictures: np.ndarray) -> np.ndarray:
    """Every picture minus its own average gray: only its lighter and darker spots are left."""
    return pictures - pictures.mean(axis=1, keepdims=True)


def usual_difference(seen: np.ndarray, frame: np.ndarray, signed: np.ndarray, apart: int) -> np.ndarray:
    """What is different in EVERY frame of a copy (a logo, blur, contrast): the average difference between
    its pictures and the signed ones they should show."""
    nearest = np.clip(np.round(frame / apart).astype(int), 0, len(signed) - 1)
    return (seen - signed[nearest]).mean(axis=0)


def usual_distance(between: np.ndarray, far: np.ndarray) -> np.ndarray:
    """For every signed picture: how far off a random other moment of its clip is (0 if there is none)."""
    return np.array([np.median(row[is_far]) if is_far.any() else 0 for row, is_far in zip(between, far)])  # noqa: B905


def another_moment(
    seen: np.ndarray, frame: np.ndarray, signed: np.ndarray, apart: int, fps: float, gap: float
) -> np.ndarray:
    """For every picture of a copy: does it look like ANOTHER moment of the clip than the one it should be?

    seen: the copy's pictures, and `frame`, which frame of the clip each one should show. signed: the clip's
    signed pictures, one every `apart` frames. gap: seconds between two frames of the copy (a slow copy shows
    a moment up to half of that early or late).
    """
    if len(seen) == 0:
        return np.zeros(0, dtype=bool)
    seen, signed = without_brightness(seen), without_brightness(signed)
    seen = seen - usual_difference(seen, frame, signed, apart)
    signed_at = np.arange(len(signed)) * apart / fps
    near = NEAR_SECONDS + gap / 2
    far = near + FAR_SECONDS
    between = distances(signed, signed)
    random = usual_distance(between, np.abs(signed_at[:, None] - signed_at[None]) >= far)
    parts = []
    for start in range(0, len(seen), AT_ONCE):
        off = distances(seen[start : start + AT_ONCE], signed)
        away = np.abs(frame[start : start + AT_ONCE, None] / fps - signed_at[None])
        off_right, off_other = np.where(away <= near, off, np.inf), np.where(away >= far, off, np.inf)
        a, b = off_right.argmin(axis=1), off_other.argmin(axis=1)  # the closest picture of each kind
        parts.append((off_right.min(axis=1), off_other.min(axis=1), random[a], between[a, b]))
    right, other, random, moved = (np.concatenate(part) for part in zip(*parts, strict=True))

    worse_than_the_rest = right > WORSE_THAN_THE_REST * np.median(right)
    suspicious = (right > SUSPICIOUS * random) | worse_than_the_rest
    other_fits_better = (other < MUCH_CLOSER * right) & (moved > NOTHING_MOVED)
    as_far_as_random = (right > AS_FAR_AS_RANDOM * random) & (random > NOTHING_MOVED)
    return (suspicious & other_fits_better) | (as_far_as_random & worse_than_the_rest)
