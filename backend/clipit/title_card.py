"""The title card's fingerprint, so nobody can put another athlete's name on a real reel.

Every reel opens with a title card ClipIt draws itself (overlays.title_card): the athlete's name,
number, position and class. The manifest signs those details, and this module makes sure the card a
recruiter SEES is the one ClipIt drew for them.

A 64-bit phash (fingerprint.py) can't tell two cards apart: it only keeps the broad light and dark
patterns, and every card has the same dark background and the same layout (José's card and Ava's
are 6 bits apart, under the threshold of 8). So the manifest also keeps a tiny 64 x 64 gray picture
of the card, and we compare a copy's card with it square by square.

Measured on a real 720p reel (biggest difference of one square, out of 255, after undoing
brightness and contrast changes, see picture_difference):
    honest copies: re-encoded at crf 35, shrunk to 640x360 or 320x180, 25 fps, VP9, a phone-style
    320x180 at 25 fps and crf 35, brighter, more contrast, gamma, sharpened ........... 0 to 18
    extreme copies: 256x144 at crf 40 ... 27, 192x108 at crf 38 ... 32
    the card with another name: "Ava Chen" 210, "Juan Martínez" 131, "José Martín" 209,
    "Josh Martinez" 71, "Jose Martinez" (accents dropped) 65; number #10 changed to #7 ... 57
So a square more than 40 off means "a different card". Some changes are too small to see at
64 x 64 (#10 to #11: 30, Midfielder to Defender: 38, class of 2028 to 2029: 13). That is why the
check results also print the signed name, number, position and class for the recruiter to compare.

Sometimes the card can't be compared at all. We can tell from the line at the bottom of it ("Verified
by ClipIt" and the reel's address), which is in the same place on every card. How far off it is:
    a good copy 2 to 6; another reel's card 26 to 63
    a terrible copy (320x180 at crf 44 and worse) 32 to 63, and then even the RIGHT name is 41 to 72 off,
        as much as a changed number
    a cropped, zoomed, mirrored or squeezed picture 88 to 153: nothing is where it should be
In the last two cases the answer is "unclear", never "changed": we don't accuse anyone on a guess.
"""

from __future__ import annotations

import base64
import binascii
from pathlib import Path

import cv2
import numpy as np

from .fingerprint import WORK_SIZE, Mask, phash_hex, shrink, small_phash

SQUARE_LIMIT = 40  # a square further off than this (of 255) means a different card (see above)
FOOTER_ROW = 56  # the bottom line is below this row of the 64
SMEARED_FOOTER, BLURRY_LIMIT = 20, 90  # footer and card this far off: the same card in a terrible copy?
MOVED_FOOTER = 80  # footer this far off: the picture was cropped or squeezed
MATCH, CHANGED, UNCLEAR = "match", "changed", "unclear"


def picture_text(small: np.ndarray) -> str:
    """A 64 x 64 gray picture as base64 text (how the manifest stores it)."""
    return base64.b64encode(np.ascontiguousarray(small, dtype=np.uint8).tobytes()).decode("ascii")


def picture_from_text(text: str) -> np.ndarray:
    """The picture back from its base64 text. Raises ValueError for anything else."""
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, TypeError) as exc:
        raise ValueError("A title card picture is base64 text.") from exc
    if len(raw) != WORK_SIZE * WORK_SIZE:
        raise ValueError("A title card picture is 64 x 64 squares.")
    return np.frombuffer(raw, dtype=np.uint8).reshape(WORK_SIZE, WORK_SIZE)


def square_differences(seen: np.ndarray, signed: np.ndarray) -> np.ndarray:
    """How far off each square is (0 to 255), after undoing brightness and contrast.

    A copy may come out a bit brighter or with more contrast (a phone app, a website's re-encode).
    So we first find the straight line a * seen + b closest to the signed picture (least squares) and
    compare with that: only differences in SHAPE are left, like different letters.
    """
    x = seen.astype(np.float64).ravel()
    y = signed.astype(np.float64).ravel()
    line = np.vstack([x, np.ones_like(x)]).T
    (a, b), *_ = np.linalg.lstsq(line, y, rcond=None)
    return np.abs(a * x + b - y).reshape(seen.shape)


def picture_difference(seen: np.ndarray, signed: np.ndarray) -> float:
    """How far off the most different square is."""
    return float(square_differences(seen, signed).max())


def compare_cards(seen: np.ndarray, signed: np.ndarray) -> str:
    """MATCH, CHANGED, or UNCLEAR (the copy is too blurry, or its picture was moved, so we can't tell)."""
    differences = square_differences(seen, signed)
    card, footer = differences.max(), differences[FOOTER_ROW:].max()
    if card <= SQUARE_LIMIT:
        return MATCH
    blurry = footer > SMEARED_FOOTER and card <= BLURRY_LIMIT
    return UNCLEAR if blurry or footer > MOVED_FOOTER else CHANGED


def title_fingerprint(reel_path: Path, title_seconds: float, mask: Mask) -> dict:
    """{"phash", "picture"} of the reel's title card, read from the middle of it.

    The card is a still picture, so any of its frames will do. The phash has the badge corner masked
    like every other hash (so the checker can compare it with the same per-frame hashes); the
    picture is the whole card.
    """
    cap = cv2.VideoCapture(str(reel_path))
    try:
        frame = None
        while cap.grab():
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("Could not read the reel's title card.")
            if cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 >= title_seconds / 2:
                break
    finally:
        cap.release()
    if frame is None:
        raise ValueError("Could not read the reel's title card.")
    small = shrink(frame)
    return {"phash": phash_hex(small_phash(small, mask)), "picture": picture_text(small)}
