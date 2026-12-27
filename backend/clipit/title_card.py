"""The title card's fingerprint, so nobody can put another athlete's name on a real reel.

Every reel opens with a title card ClipIt draws itself (overlays.title_card): the athlete's name,
number, position and class. The manifest signs those details, and this module makes sure the card a
recruiter SEES is the one ClipIt drew for them.

A 64-bit phash (fingerprint.py) can't tell two cards apart: it only keeps the broad light and dark
patterns, and every card has the same dark background and the same layout (José's card and Ava's
are 6 bits apart, under the threshold of 8). So the manifest also keeps a tiny 64 x 64 gray picture
of the card, and we compare a copy's card with it square by square.

1. Two cards are the same if no square is more than 40 (of 255) off, after undoing brightness and contrast
   changes (picture_difference). The reel's address at the very bottom doesn't count: every reel has another
   one, also two reels of the same athlete.
2. If they aren't the same, that has three possible reasons: other words, a bad copy, or a picture that was
   cropped or moved a little. So we first nudge the copy until it fits as well as it can (card_fit.py). And we
   look at something that is the same on EVERY card, the words "Verified by ClipIt": how far off those are
   shows how bad the copy is.
3. We say "changed" only if the athlete's details are still more than 50 off, and more than 6 times as far off
   as those words. Otherwise it's "unclear", and the page asks people to read the card themselves.

Measured on cards for made-up athletes in 6 shapes, none of them used to choose the limits:
    their own card, 2,550 copies (shrunk, cropped, moved, turned, with an app's marks, much too compressed):
        "changed" 19 times. 18 of those were squeezed to 60 kbit/s and 1 was blurred beyond reading.
    their own card with a big play button over the name: always "changed" (30 of 30)
    another athlete's card, 2,010 copies: "changed" 1,997 times, "unclear" 13 times, never "match"
    the same, with the words "Verified by ClipIt" moved, resized or redrawn: 1,203 of 1,470 "changed", the
        rest "unclear"
    only another number: 42 of 90 "match", because a digit is about one square wide. One letter in a long name
        can be too small to see too. So the results also print the signed details for people to compare.
"""

from __future__ import annotations

import base64
import binascii
from pathlib import Path

import cv2
import numpy as np

from .card_fit import NO_NUDGE, SEEN_SIZE, Nudge, best_nudge, nudged
from .fingerprint import WORK_SIZE, Mask, phash_hex, shrink, small_phash

# Which of the 64 rows show what (overlays.title_card draws every card in the same places):
DETAILS_ROWS = slice(15, 49)  # the athlete's name, number, position and class
WORDS_ROWS = slice(56, 59)  # "Verified by ClipIt", the same on every card
CARD_ROWS = slice(0, 59)  # everything but the reel's address

SQUARE_LIMIT = 40  # no square of the right card is further off than this (of 255), in a good copy
CHANGED_LIMIT = 50  # a changed card is further off than this, after nudging...
TIMES_WORSE = 6  # ...and more than this many times as far off as the words (see above)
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


def seen_picture(frame: np.ndarray) -> np.ndarray:
    """A copy's frame as compare_cards wants it: gray, and 4 times finer than the signed picture."""
    return shrink(frame, SEEN_SIZE)


def compare_cards(seen: np.ndarray, signed: np.ndarray) -> str:
    """MATCH, CHANGED, or UNCLEAR (too blurry, or something else is odd, so we can't tell).

    seen: the copy's seen_picture. signed: the 64 x 64 picture from the manifest.
    """

    def difference(rows: slice, nudge: Nudge = NO_NUDGE) -> float:
        return picture_difference(nudged(seen, nudge)[rows], signed[rows])

    if difference(CARD_ROWS) <= SQUARE_LIMIT:
        return MATCH
    # Both parts get their best chance: we nudge each one until it fits as well as it can. A crop moves the
    # whole picture, so the nudge that fits the words is a good place to start for the details too.
    for_words = best_nudge(seen, signed, WORDS_ROWS)
    words = min(difference(WORDS_ROWS), difference(WORDS_ROWS, for_words))
    details = min(
        difference(DETAILS_ROWS, nudge)
        for nudge in (
            NO_NUDGE,
            best_nudge(seen, signed, DETAILS_ROWS),
            best_nudge(seen, signed, DETAILS_ROWS, start=for_words),
        )
    )
    return CHANGED if details > max(CHANGED_LIMIT, TIMES_WORSE * words) else UNCLEAR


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
