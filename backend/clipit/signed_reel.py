"""What the checker needs from a signed manifest (manifest.py), read and sanity-checked.

The signature (signing.py) says the manifest is the one ClipIt wrote. This only makes sure it has
the shape reel_check.py needs, so a hand-edited file gives a clear error instead of a crash.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .fingerprint import Mask, phash_from_hex
from .moments import PICTURE_SIZE, pictures_from_text
from .title_card import picture_from_text

DAMAGED = "This reel's signed record is damaged."


class BadManifest(ValueError):
    """The manifest isn't shaped like one we signed (someone edited it by hand)."""


@dataclass
class Clip:
    """One signed clip, ready for numpy."""

    index: int
    source_start: float
    source_end: float
    reel_start: float
    reel_end: float
    first: int  # the reel frame (at the reel's fps) the clip starts on
    hashes: np.ndarray  # every frame's hash (uint64)
    checkpoints: np.ndarray  # which frames are the manifest's half-second points (counted in results)
    pictures: np.ndarray | None = None  # a tiny picture of every `apart`-th frame (None: an older reel)


@dataclass
class SignedReel:
    """What the checker needs from a manifest."""

    mask: Mask
    fps: float
    title_seconds: float
    title_phash: int | None
    title_picture: np.ndarray | None
    clips: list[Clip]
    apart: int = 1  # how many frames lie between two tiny pictures (moments.py)


def read_manifest(manifest: dict) -> SignedReel:
    """The parts of a manifest the checker uses. Raises BadManifest."""
    try:
        reel = manifest["reel"]
        badge = reel["badge"]
        mask = (float(badge["x"]), float(badge["y"]), float(badge["w"]), float(badge["h"]))
        fps, title = float(reel["fps"]), float(reel["title_card_seconds"])
        card = reel["title_card"] if title > 0 else None
        clips = []
        for row, frames in zip(manifest["clips"], reel["frame_phashes"], strict=True):
            seconds = [float(row[key]) for key in ("source_start", "source_end", "reel_start", "reel_end")]
            hashes = np.array([phash_from_hex(value) for value in frames], dtype=np.uint64)
            into = [round((float(point["reel_t"]) - seconds[2]) * fps) for point in row["frames"]]
            points = np.clip(np.array(into, dtype=np.int64), 0, max(0, len(hashes) - 1))
            clips.append(Clip(int(row["index"]), *seconds, round(seconds[2] * fps), hashes, points))
        apart = _add_pictures(clips, reel["moments"]) if "moments" in reel else 1
        signed = SignedReel(
            mask, fps, title, phash_from_hex(card["phash"]) if card else None,
            picture_from_text(card["picture"]) if card else None, clips, apart,
        )  # fmt: skip
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise BadManifest(DAMAGED) from exc
    if not clips or not math.isfinite(fps) or fps <= 0 or not all(_whole(clip, fps) for clip in clips):
        raise BadManifest(DAMAGED)
    return signed


def _add_pictures(clips: list[Clip], moments: dict) -> int:
    """Give every clip its tiny pictures. Returns how many frames lie between two of them."""
    apart = moments["every_frames"]
    if moments["size"] != PICTURE_SIZE or not isinstance(apart, int) or not 1 <= apart <= 1000:
        raise ValueError("Pictures are 16 x 16, and a whole number of frames apart.")
    for clip, text in zip(clips, moments["pictures"], strict=True):
        clip.pictures = pictures_from_text(text)
        if len(clip.pictures) != math.ceil(len(clip.hashes) / apart):
            raise ValueError("A clip has too many or too few pictures.")
    return apart


def _whole(clip: Clip, fps: float) -> bool:
    """A hash for every frame of the clip, and at least one checkpoint."""
    frames = (clip.reel_end - clip.reel_start) * fps
    return clip.hashes.size > 0 and abs(clip.hashes.size - frames) < 0.5 and clip.checkpoints.size > 0
