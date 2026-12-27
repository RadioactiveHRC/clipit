"""Made-up reels and copies for testing the checker's logic (test_m5_reel_check.py, test_m5_reel_walk.py).

No video is decoded here: an Upload is just "frame k is shown at k/fps and has hash H". The "film" is a
row of random 64-bit hashes (two random hashes differ in about 32 bits, far above the threshold), so
every moment is unmistakable and each test controls exactly what the copy contains. The title card is
one hash plus a little 64 x 64 picture (title_card.py compares those pictures).
"""

from dataclasses import dataclass

import numpy as np

from clipit import reel_judge
from clipit.card_fit import SEEN_SIZE
from clipit.fingerprint import WORK_SIZE, phash_hex
from clipit.title_card import picture_text
from clipit.upload_frames import Upload, box_of

FPS = 10
MASK = (0.8, 0.9, 0.15, 0.08)
FILM = [int(h) for h in np.random.default_rng(5).integers(0, 2**64 - 1, size=400, dtype=np.uint64)]
FOREIGN = [int(h) for h in np.random.default_rng(6).integers(0, 2**64 - 1, size=100, dtype=np.uint64)]
TITLE = 30  # frames (3 s)
# Reel: title card, then film frames 50-99 (clip 0, 5 s), then film frames 200-239 (clip 1, 4 s).
CLIPS = [(50, 50), (200, 40)]
PLAYER = {"name": "José Martínez", "number": "10", "position": "Midfielder", "grad_year": 2028}


@dataclass
class Card:
    """A title card frame: its hash, and the little picture the checker keeps for it."""

    hash: int
    picture: np.ndarray


CARD_PICTURE = np.random.default_rng(7).integers(0, 256, size=(64, 64)).astype(np.uint8)
RENAMED = CARD_PICTURE.copy()
RENAMED[24:32, 8:56] = 255 - RENAMED[24:32, 8:56]  # the name line says something else
CARD = Card(int(FOREIGN[99]), CARD_PICTURE)


def reel_frames() -> list:
    frames: list = [CARD] * TITLE
    for first, count in CLIPS:
        frames = frames + FILM[first : first + count]
    return frames


def point(film_frame: int, reel_frame: int) -> dict:
    return {"source_t": film_frame / FPS, "reel_t": reel_frame / FPS, "phash": phash_hex(FILM[film_frame])}


def make_manifest(clips=CLIPS, reel_sha="reel-sha", reel_id="abcdefghij") -> dict:
    rows, every, start = [], [], TITLE
    for index, (first, count) in enumerate(clips):
        ks = list(range(0, count, 5)) + ([count - 1] if (count - 1) % 5 else [])
        rows.append({
            "index": index, "source_start": first / FPS, "source_end": (first + count) / FPS,
            "reel_start": start / FPS, "reel_end": (start + count) / FPS,
            "frames": [point(first + k, start + k) for k in ks],
        })  # fmt: skip
        every.append([phash_hex(FILM[first + k]) for k in range(count)])
        start += count
    reel = {
        "sha256": reel_sha, "title_card_seconds": TITLE / FPS, "badge": dict(zip("xywh", MASK, strict=True)),
        "fps": FPS, "title_card": {"phash": phash_hex(CARD.hash), "picture": picture_text(CARD.picture)},
        "frame_phashes": every,
    }  # fmt: skip
    return {"reel_id": reel_id, "player": PLAYER, "reel": reel, "clips": rows}


def upload_of(frames: list, sha="copy-sha", fps=FPS) -> Upload:
    """What hash_upload would see in a file showing these frames (cards keep their pictures)."""
    hashes = [frame.hash if isinstance(frame, Card) else frame for frame in frames]
    finer = np.ones((SEEN_SIZE // WORK_SIZE,) * 2, np.uint8)  # the checker keeps a copy's card finer
    pictures = {k: np.kron(frame.picture, finer) for k, frame in enumerate(frames) if isinstance(frame, Card)}
    times = np.arange(len(frames)) / fps
    return Upload(
        times, {box_of(MASK): np.array(hashes, dtype=np.uint64)}, len(frames) / fps, 640, 360, sha, 1 / fps,
        pictures,
    )  # fmt: skip


def check(frames: list, manifest=None, **kwargs) -> dict:
    return reel_judge.check_upload(upload_of(frames, **kwargs), manifest or make_manifest())


def statuses(result: dict) -> list[str]:
    return [clip["status"] for clip in result["clips"]]


def nudge(frame, bits: int):
    """The same frame with its lowest `bits` bits flipped (a re-encoded copy of it)."""
    if isinstance(frame, Card):
        return Card(nudge(frame.hash, bits), frame.picture)
    return frame ^ ((1 << bits) - 1)


def at_30_fps(frames: list) -> list:
    """The same video at 30 frames a second (every frame shown 3 times)."""
    return [frame for frame in frames for _ in range(3)]
