"""The title card's fingerprint, so nobody can put another athlete's name on a real reel.

Every reel opens with a title card ClipIt draws itself (overlays.title_card): the athlete's name,
number, position and class. The manifest signs those details, and this module makes sure the card a
recruiter SEES is the one ClipIt drew for them.

A 64-bit phash (fingerprint.py) can't tell two cards apart: it only keeps the broad light and dark
patterns, and every card has the same dark background and the same layout (José's card and Ava's
are 6 bits apart, under the threshold of 8). So the manifest also keeps a tiny 64 x 64 gray picture
of the card, and we compare a copy's card with it square by square.

Two cards are the same if no square is more than 40 (of 255) off, after undoing brightness and contrast
changes (picture_difference). Copies the way apps make them (half size, 25 fps, VP9, brighter, more
contrast, sharpened) are at most 27 off, and another name is at least 58 off. Some changes are too small to
see at 64 x 64 (#10 to #11, class of 2028 to 2029). That is why the check results also print the signed
name, number, position and class for the recruiter to compare.

A square that is further off means "a different card", or just a terrible copy. To tell which, we look at
something that is the same on EVERY card: the words "Verified by ClipIt" near the bottom. How far off they
are shows how bad the copy is. We say "changed" only if the card is more than 6 times as far off as they
are, and "unclear" otherwise: we don't accuse anyone on a guess. Measured on copies of cards in 8 sizes:
    the right card in 1,536 copies, most of them made terrible on purpose (tiny, smeared, cropped,
        mirrored, with bars): never "changed"; at most 6.0 times as far off as the words
    another reel's card in 714 copies like the ones people send: "changed" 695 times, "unclear" 18 times,
        and one "match", where only the number was another one
"""

from __future__ import annotations

import base64
import binascii
from pathlib import Path

import cv2
import numpy as np

from .fingerprint import WORK_SIZE, Mask, phash_hex, shrink, small_phash

SQUARE_LIMIT = 40  # no square of the right card is further off than this (of 255), in a good copy
WORDS_ROWS = slice(56, 59)  # where "Verified by ClipIt" is, on every card (overlays._draw_footer)
TIMES_WORSE = 6  # a changed card is more than this many times as far off as those words (see above)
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
    card = picture_difference(seen, signed)
    if card <= SQUARE_LIMIT:
        return MATCH
    words = picture_difference(seen[WORDS_ROWS], signed[WORDS_ROWS])  # the same words on every card
    return CHANGED if card > TIMES_WORSE * words else UNCLEAR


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
