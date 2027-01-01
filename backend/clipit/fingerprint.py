"""Perceptual fingerprints of video frames, so a re-encoded or shrunk copy of a clip still matches.

A SHA-256 (hashing.py) changes completely if a single byte of a file changes. That is perfect for
"is this the exact file?", but useless for "is this the same PICTURE?": a recruiter's copy of a reel
may have been re-encoded by a website or shrunk to fit a phone, so every byte is different.

A perceptual hash ("phash") is a 64-bit summary of what a picture LOOKS like:
1. turn the frame gray and shrink it to 64 x 64 squares by averaging (tiny details and compression
   noise average away, and a 1280x720 frame and a 320x180 copy of it end up almost the same),
2. paint the badge's squares flat gray (see below),
3. imagehash.phash: shrink to 32 x 32, take the DCT (the math JPEG uses) to describe the picture as
   broad light/dark patterns, keep the 8 x 8 broadest ones, and write 1 for each pattern stronger
   than the middle one, else 0.
Two pictures that look alike get hashes that differ in only a few of the 64 bits. The number of
bits that differ is the "Hamming distance": 0 = the same picture, about 32 = unrelated pictures.

The reel has a small "Verified by ClipIt" badge that the original film doesn't have. We paint the
badge's corner gray in BOTH pictures before hashing, so the badge can't change the hash.
"""

from __future__ import annotations

import math

import cv2
import imagehash
import numpy as np
from PIL import Image

HASH_EVERY_SECONDS = 0.5  # the manifest stores one hash per half second of every clip
WORK_SIZE = 64  # frames are shrunk to 64 x 64 gray squares before masking and hashing
MASK_GRAY = 128  # the flat mid-gray painted over the badge

# The largest Hamming distance (out of 64 bits) we still call "the same picture".
#
# Measured on 720p reels ClipIt cut from our test games (photos of people moved over a drawn field, with a
# still and a panning camera), frame by frame against the same moment of the signed reel, badge masked:
#   honest copies: re-encoded, shrunk to 640x360 or 320x180, 5 to 120 frames a second, WebM,
#                  240p at crf 40, a phone app's 320x180 ............................. 0 to 4 bits
#   copies that lost their color tags (some converters do that), gray, gamma .......... median 4, max 10
#   the same fixed camera at a WRONG moment (2+ s away) ............ 1% under 6, 5% under 10, median 18
#   a mirrored copy .......... 16 or more;    another video .......... 18 or more, median 32
# So 8 is above nearly every honest frame and far below other footage. But look at the "wrong moment"
# line: with a fixed camera, SOME frames of another moment pass. One frame alone proves nothing. That is
# why the checker never asks "does this look like some moment of the reel?". It walks through all the
# frames in order (reel_walk.py), and what counts is that they stay in step. We tried it: on our test
# games and on a real game, a whole clip replaced by any other stretch of the same film was caught every
# time (over 1,900 tries; the only ones that passed were 0.13 s off, which is the same play). But a second
# or two can pass, and with a still camera and tiny players even a whole clip did (5 of 100; see README).
MATCH_THRESHOLD = 8

Mask = tuple[float, float, float, float]  # (x, y, w, h) as fractions of the frame's width and height


def mask_box(shape: tuple[int, ...], mask: Mask) -> tuple[int, int, int, int]:
    """The (x1, y1, x2, y2) pixel box a fraction mask covers in an image of this shape.

    Rounded OUTWARD, so a pixel the badge only partly covers is painted too.
    """
    height, width = shape[:2]
    x, y, w, h = mask
    x1 = min(width, max(0, math.floor(x * width)))
    y1 = min(height, max(0, math.floor(y * height)))
    x2 = min(width, max(0, math.ceil((x + w) * width)))
    y2 = min(height, max(0, math.ceil((y + h) * height)))
    return x1, y1, x2, y2


def shrink(image_bgr: np.ndarray, size: int = WORK_SIZE) -> np.ndarray:
    """The frame as size x size gray squares (step 1 of the hash).

    Halving first is only for speed: OpenCV averages 2 x 2 blocks very quickly, but a direct
    1280x720 -> 64x64 shrink is about 10 times slower. Both average every pixel in the end.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    while min(gray.shape[:2]) >= 4 * size:
        gray = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def small_phash(small: np.ndarray, mask: Mask | None = None) -> int:
    """Steps 2 and 3: paint the mask gray on a shrunk frame (a copy), then phash it."""
    if mask is not None:
        small = small.copy()
        x1, y1, x2, y2 = mask_box(small.shape, mask)
        small[y1:y2, x1:x2] = MASK_GRAY
    bits = imagehash.phash(Image.fromarray(small)).hash.flatten()
    # Read the 64 yes/no answers as one binary number (the first answer is the highest bit), the
    # same order imagehash uses when it prints a hash as hex.
    return int("".join("1" if bit else "0" for bit in bits), 2)


def frame_phash(image_bgr: np.ndarray, mask: Mask | None = None) -> int:
    """The 64-bit perceptual hash of a frame (BGR, any size) as a whole number.

    mask = (x, y, w, h) as FRACTIONS of the frame size, e.g. the badge's corner: that area is painted
    flat gray first, so it can't change the hash.
    """
    return small_phash(shrink(image_bgr), mask)


def hamming(a: int, b: int) -> int:
    """How many of the 64 bits differ between two hashes (0 = same picture, ~32 = unrelated)."""
    return (a ^ b).bit_count()


def phash_hex(h: int) -> str:
    """A hash as 16 lowercase hex characters, like "c3a1f00e9b2d4477" (how the manifest stores it)."""
    if not 0 <= h < 2**64:
        raise ValueError("A phash must fit in 64 bits.")
    return f"{h:016x}"


def phash_from_hex(s: str) -> int:
    """The hash back from its 16 hex characters. Raises ValueError for anything else."""
    if not isinstance(s, str) or len(s) != 16 or any(c not in "0123456789abcdef" for c in s):
        raise ValueError("A phash is 16 lowercase hex characters.")
    return int(s, 16)
