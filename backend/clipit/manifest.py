"""The signed manifest: ClipIt's promise about where every clip of a reel came from.

For each finished reel we write three kinds of files next to reel.mp4:
    reels/<id>/manifest.json   what we promise (below), as JSON
    reels/<id>/manifest.sig    the Ed25519 signature of that JSON (signing.py), as base64 text
    reels/<id>/source-<n>.mp4  clip n's stretch of the ORIGINAL film, same frames, no badge

The manifest says: this reel (its SHA-256) was cut from this game film (its SHA-256), for this athlete,
and clip n is these seconds of the film. It stores a perceptual hash (fingerprint.py) of EVERY frame of
every clip ("reel" -> "frame_phashes"; "clips" -> "frames" repeats one every half second, with its time
in the film and in the reel), a tiny picture of every tenth of a second, which shows where the players are
(moments.py), and a fingerprint of the title card with the athlete's name (title_card.py). So a copy of the
reel can later be checked frame by frame, even after a website re-encodes it (reel_check.py).

The frame hashes are read from source-<n>.mp4, which reel_render cuts from the film exactly like the
reel's clip (same seek, same frame picking), so its frame k IS the reel's frame k of that clip, even
for a phone film whose frame rate wobbles.

Privacy: only the clips' own stretches of film are ever made public, never the whole game. The tiny pictures
are public too, and not blurred. They have only 16 x 16 gray squares for the whole picture. In a wide shot a
face is less than one square. In a close-up a head can be a few: you can see that somebody is there, not who.
"""

from __future__ import annotations

import logging
import math
import shutil
import threading
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from . import reel_render
from .fingerprint import HASH_EVERY_SECONDS, MATCH_THRESHOLD, Mask, phash_hex, shrink, small_phash
from .hashing import sha256_file
from .moments import PICTURE_SIZE, frames_apart, pictures_text, tiny_picture
from .reel_render import ClipPlan
from .reels_api import REEL_ID, reel_key
from .scratch import scratch_dir
from .signed_reel import DAMAGED, read_manifest
from .signing import canonical_json, load_or_create_key, sign_manifest
from .storage import Storage
from .title_card import title_fingerprint
from .videos import VIDEO_ID_PATTERN, source_key, video_folder

logger = logging.getLogger(__name__)

VERSION = 1
KIND = "clipit-reel-manifest"

# One lock per reel, so two visitors opening an old reel's verify page at the same moment can't
# both sign it. _locks_guard only protects the dictionary itself, for a moment.
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


class NotSignable(Exception):
    """This reel can't be signed: it isn't finished, or the game film it was cut from is gone or changed."""


class DamagedRecord(ValueError):
    """The saved manifest or reel.json isn't readable any more (cut off, or edited by hand)."""


def manifest_key(reel_id: str) -> str:
    return reel_key(reel_id, "manifest.json")


def signature_key(reel_id: str) -> str:
    return reel_key(reel_id, "manifest.sig")


def segment_key(reel_id: str, index: int) -> str:
    return reel_key(reel_id, f"source-{index}.mp4")


def _r3(value: float) -> float:
    """Every number in the manifest is rounded to 3 decimals (a millisecond)."""
    return round(float(value), 3)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


# --- Small pure helpers (easy to unit-test) ---


def badge_fractions(reel: dict) -> dict:
    """Where the badge sits, as fractions of the reel frame: {"x", "y", "w", "h"}.

    Fractions (not pixels) so the same corner can be blanked out in a copy of ANY size.
    """
    width, height, badge = reel["width"], reel["height"], reel["badge"]
    return {
        "x": _r3(badge["x"] / width),
        "y": _r3(badge["y"] / height),
        "w": _r3(badge["width"] / width),
        "h": _r3(badge["height"] / height),
    }


def mask_of(badge: dict) -> Mask:
    return (badge["x"], badge["y"], badge["w"], badge["h"])


def sample_frames(out_frames: int, rate: Fraction) -> list[int]:
    """Which frames of a clip (0 = its first) get a stored hash: one every 0.5 s, plus the very last.

    At 29.97 fps half a second is 14.985 frames, so we take the nearest whole frame each time.
    """
    every = Fraction(HASH_EVERY_SECONDS) * rate  # frames per half second
    picked, n = [], 0
    while (k := math.floor(n * every + Fraction(1, 2))) < out_frames:
        picked.append(k)
        n += 1
    if picked[-1] != out_frames - 1:
        picked.append(out_frames - 1)  # always check how the clip ENDS too
    return picked


def clip_points(plan: dict, reel_start: float, rate: Fraction) -> list[tuple[int, float, float]]:
    """(frame k of the clip, source_t, reel_t) for each half-second point of one clip.

    Reel frame k of a clip is shown k / rate seconds into the clip, and it shows the film k / rate
    seconds after the clip's start in the film: the same moment on both clocks.
    """
    points = []
    for k in sample_frames(plan["out_frames"], rate):
        into_clip = float(Fraction(k) / rate)
        points.append((k, _r3(plan["source_start"] + into_clip), _r3(reel_start + into_clip)))
    return points


# --- Reading the film ---


def read_clip(path: Path, mask: Mask, apart: int) -> tuple[list[int], list[np.ndarray]]:
    """(the phash of every frame of a video, in order, with the badge corner masked; a tiny picture of every
    `apart`-th frame, see moments.py)."""
    cap = cv2.VideoCapture(str(path))
    hashes: list[int] = []
    pictures: list[np.ndarray] = []
    try:
        if not cap.isOpened():
            raise ValueError("Could not open a cut clip.")
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            small = shrink(frame)
            if len(hashes) % apart == 0:
                pictures.append(tiny_picture(small))
            hashes.append(small_phash(small, mask))
    finally:
        cap.release()
    return hashes, pictures


def _film_path(store: Storage, reel: dict) -> tuple[dict, Path]:
    """The source video's meta.json and the film's path, or NotSignable if the film is gone."""
    video_id = reel.get("video_id", "")
    meta_key = f"{video_folder(video_id)}/meta.json"
    if not VIDEO_ID_PATTERN.fullmatch(video_id) or not store.exists(meta_key):
        raise NotSignable("The game film this reel was cut from was deleted.")
    meta = store.read_json(meta_key)
    path = store.local_path(source_key(meta))
    if not path.is_file():
        raise NotSignable("The game film this reel was cut from was deleted.")
    return meta, path


# --- Building, signing and saving ---


def _segments(store: Storage, reel: dict) -> list[Path]:
    """Each clip's stretch of the film (source-<n>.mp4), cut now if it isn't saved yet."""
    keys = [segment_key(reel["reel_id"], index) for index in range(len(reel["plan"]))]
    if not all(store.exists(key) for key in keys):
        cut_source_segments(store, reel)
    return [store.local_path(key) for key in keys]


def build_manifest(store: Storage, reel: dict) -> dict:
    """The manifest for a finished reel.json (EXACTLY what gets signed).

    Reads the film, the reel and the clips' source segments; saves nothing except cutting the
    segments if they aren't there yet.
    """
    meta, film = _film_path(store, reel)
    # We are about to promise "these hashes come from the film with THIS fingerprint", so check that
    # the film on disk really is the one the reel was cut from (about 1 s per GB).
    if sha256_file(film) != reel["source_sha256"]:
        raise NotSignable("The game film changed since this reel was made.")
    rate = Fraction(reel["rate"])
    badge = badge_fractions(reel)
    every_frame, pictures, apart = [], [], frames_apart(rate)
    for plan, segment in zip(reel["plan"], _segments(store, reel), strict=True):
        hashes, tiny = read_clip(segment, mask_of(badge), apart)
        if len(hashes) != plan["out_frames"]:
            raise ValueError("A clip's stretch of film has the wrong number of frames.")
        every_frame.append(hashes)
        pictures.append(pictures_text(tiny))
    clips = [
        {
            "index": clip["index"],
            "source_start": _r3(clip["source_start"]),
            "source_end": _r3(clip["source_end"]),
            "reel_start": _r3(clip["reel_start"]),
            "reel_end": _r3(clip["reel_end"]),
            "frames": [
                {"source_t": source_t, "reel_t": reel_t, "phash": phash_hex(hashes[k])}
                for k, source_t, reel_t in clip_points(plan, clip["reel_start"], rate)
            ],
        }
        for clip, plan, hashes in zip(reel["clips"], reel["plan"], every_frame, strict=True)
    ]
    player = reel["player"]
    reel_file = store.local_path(reel_key(reel["reel_id"], "reel.mp4"))
    return {
        "version": VERSION,
        "kind": KIND,
        "reel_id": reel["reel_id"],
        "created_at": reel["created_at"],
        "signed_at": _now(),
        # Signed, so nobody can swap the name on the title card and keep a valid signature.
        "player": {key: player[key] for key in ("name", "number", "position", "grad_year")},
        "source": {
            "sha256": reel["source_sha256"],
            "duration": _r3(meta["duration"]),
            "width": meta["width"],
            "height": meta["height"],
            "fps": _r3(meta["fps"]),
        },
        "reel": {
            "sha256": sha256_file(reel_file),
            "duration": _r3(reel["duration"]),
            "width": reel["width"],
            "height": reel["height"],
            "title_card_seconds": _r3(reel["title_card_seconds"]),
            "badge": badge,
            "fps": _r3(rate),
            # The card with the athlete's name (title_card.py), and every frame of every clip:
            # frame_phashes[n][k] is frame k of clip n, shown k / fps seconds after its reel_start.
            "title_card": title_fingerprint(reel_file, reel["title_card_seconds"], mask_of(badge)),
            "frame_phashes": [[phash_hex(value) for value in hashes] for hashes in every_frame],
            # Tiny pictures that show where everybody is (moments.py): pictures[n] has frame 0, every_frames,
            # 2 * every_frames... of clip n, size x size bytes each, as base64.
            "moments": {"size": PICTURE_SIZE, "every_frames": apart, "pictures": pictures},
        },
        "hashing": {
            "algorithm": "phash-64",
            "every_seconds": HASH_EVERY_SECONDS,
            "masked": "badge",
            "match_threshold": MATCH_THRESHOLD,
        },
        "clips": clips,
    }


def cut_source_segments(store: Storage, reel: dict) -> None:
    """Save each clip's stretch of the original film (same frames and size as the reel, NO badge).

    The verify page plays these next to the reel's clips, so anyone can see they are the same.
    reel_render.render_clip cuts it exactly like the reel's clip; concat() with a single part then
    turns its sound into AAC and moves the index to the front (+faststart) so it plays while loading.
    """
    _, film = _film_path(store, reel)
    size, rate, source_rate = (reel["width"], reel["height"]), Fraction(reel["rate"]), reel["source_rate"]
    with scratch_dir(store, "clipit-segments-") as folder:
        for index, plan in enumerate(reel["plan"]):
            part, out = folder / "part.mp4", folder / f"source-{index}.mp4"
            reel_render.render_clip(
                film, ClipPlan(**plan), Fraction(source_rate), size, rate, None, None, reel["has_audio"],
                part, reel.get("video_start", 0.0),
            )  # fmt: skip
            reel_render.concat([part], out)
            with out.open("rb") as src, store.open_write(segment_key(reel["reel_id"], index)) as dst:
                shutil.copyfileobj(src, dst)
            part.unlink()
            out.unlink()


def _lock_for(reel_id: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(reel_id, threading.Lock())


def load_signed(store: Storage, reel_id: str) -> tuple[dict, str] | None:
    """The saved (manifest, signature) of a reel, or None if it was never signed. Builds nothing.

    Raises DamagedRecord if the file isn't a manifest at all. (One that was edited but still has the
    right shape is returned as it is: its signature won't fit.)
    """
    if not REEL_ID.fullmatch(reel_id):
        return None
    if not (store.exists(signature_key(reel_id)) and store.exists(manifest_key(reel_id))):
        return None
    signature = store.read_bytes(signature_key(reel_id)).decode("utf-8", errors="replace").strip()
    try:
        manifest = store.read_json(manifest_key(reel_id))
        canonical_json(manifest)  # NaN and Infinity can be read, but never sent or signed
        read_manifest(manifest)
    except ValueError as exc:  # (BadManifest is one too)
        raise DamagedRecord(DAMAGED) from exc
    return manifest, signature


def ensure_signed(store: Storage, reel_id: str) -> tuple[dict, str]:
    """The reel's (manifest, signature): built, signed and saved the first time, read back after that.

    Called at the end of every reel render (before the reel says "done"), and by the verify page for
    reels made before Milestone 5. An existing manifest is NEVER re-signed: if someone edits it on
    disk, the old signature stops matching and the verify page shows that.
    """
    if not REEL_ID.fullmatch(reel_id):
        raise NotSignable("Reel not found.")
    with _lock_for(reel_id):
        saved = load_signed(store, reel_id)
        if saved is not None:
            return saved
        if not store.exists(reel_key(reel_id)):
            raise NotSignable("Reel not found.")
        reel = store.read_json(reel_key(reel_id))
        finished = reel.get("badge") and reel.get("duration") and store.exists(reel_key(reel_id, "reel.mp4"))
        if reel.get("status") == "error" or not finished:
            raise NotSignable("This reel isn't finished.")
        manifest = build_manifest(store, reel)  # (cuts the source segments first: it hashes them)
        signature = sign_manifest(manifest, load_or_create_key(store))
        store.write_json(manifest_key(reel_id), manifest)
        # The signature is saved LAST: a reel only counts as signed once both files are there.
        with store.open_write(signature_key(reel_id)) as f:
            f.write(signature.encode("ascii"))
        logger.info("Signed reel %s", reel_id)
        return manifest, signature
