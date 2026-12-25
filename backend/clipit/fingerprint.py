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
# Measured on the Milestone 4 test game (a real 720p reel with 3 clips; badge masked; each of the 41
# stored points compared with the copy's frames within 1 frame of where it should be):
#   honest copies, same moment:  the reel itself, re-encoded at crf 35, shrunk to 640x360 or 320x180,
#                                re-encoded at 25 or 60 fps, VP9/WebM ............ max 2
#                                320x180 + 25 fps + crf 35 at once, 240p at crf 40,
#                                a brightness/contrast/color filter ............... max 4
#   a WRONG moment of the same game (2+ s away) ...... min 2, 1% at 6, 5% at 10, median 18
#   two different videos (another fake game, moving rectangles) ......... min 18, median 32+
#   a mirrored copy (flipped left to right), same moment ................ min 16, median 22
#   letterboxed (black bars added) min 14; cropped 5% at each edge: min 2, median 8, max 14
# The danger is the middle line: a fixed camera filming a mostly still field makes far-apart moments
# look alike. So the checker only ever compares a frame with the moment the signed manifest CLAIMS
# (never "any moment that looks similar"), and a clip only matches if EVERY stored point passes.
# Swapping a clip for another stretch of the same game passed at most 54% of a clip's points at 8,
# but 85% at 10 and 93% at 12 (where it starts to come close to fooling the check). End to end at 8,
# swapping the 2nd clip for each of 130 other stretches of the game never verified (best: 11 of 14).
# 8 leaves room above every honest copy (4) and sits well below mirrored or unrelated video (14+).
# (A cropped copy is "altered": cropping changes what the recruiter sees, so that's fair.)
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


def shrink(image_bgr: np.ndarray) -> np.ndarray:
    """The frame as WORK_SIZE x WORK_SIZE gray squares (steps 1 of the hash).

    Halving first is only for speed: OpenCV averages 2 x 2 blocks very quickly, but a direct
    1280x720 -> 64x64 shrink is about 10 times slower. Both average every pixel in the end.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    while min(gray.shape[:2]) >= 4 * WORK_SIZE:
        gray = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return cv2.resize(gray, (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_AREA)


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
