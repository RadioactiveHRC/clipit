"""Milestone 5 spec tests: a fake game that a perceptual hash can tell apart moment by moment.

Why not reuse the Milestone 4 fake game? It is a still background with a few small players on it,
so two different moments look almost the same to phash (measured: as close as 2 bits). Here the
"camera" pans across a big random pattern instead, a quarter of the picture per second. Measured
with imagehash.phash (64 bits, badge corner hidden), 640x360 at 10 fps:
    the same frame after an H.264 round trip ....................... 0-2 bits
    re-encoded at crf 35 AND shrunk to 320x180 ..................... 0-4 bits
    the frame 0.1 s later (next frame) ............................. 2-16 bits
    0.5 s later ...................................................... 22+ bits
    1 s or more later ................................................ 18+ bits
    the same frame mirrored .......................................... 24+ bits
    another game (another random pattern) ............................ 20+ bits

Reels are made through the real API (POST /api/videos/{id}/reels). Only "find plays" is skipped:
we write plays.json with the plays we want (finding plays is Milestone 4's job, tested there).
"""

from __future__ import annotations

import base64
import subprocess
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from fastapi.testclient import TestClient

from clipit import jobs, storage
from clipit.app import app
from clipit.media import ffmpeg_exe

W, H, FPS, SECONDS = 640, 360, 10, 20
PLAYER = {"name": "Zoë O'Quinn-Marsh", "number": "23", "position": "Wing/Forward", "grad_year": 2027}
# Seconds of the game. Reel A = p1 + p2, reel B = p3 (a part of the game reel A doesn't use).
PLAYS = {"p1": (2.0, 7.0), "p2": (10.0, 14.0), "p3": (15.5, 18.5)}


# --- Making videos ---


def noise_field(seed: int, width: int, height: int) -> np.ndarray:
    """A smooth random color pattern: blobs about width/26 px across (they survive compression)."""
    cell = max(4, width // 26)
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, size=(height // cell + 2, width // cell + 2, 3)).astype(np.float32)
    big = cv2.resize(small, (width + 2 * cell, height + 2 * cell), interpolation=cv2.INTER_CUBIC)
    return np.clip(big[cell : cell + height, cell : cell + width], 0, 255).astype(np.uint8)


def game_frames(
    seed: int = 1, seconds: float = SECONDS, fps: float = FPS, size: tuple[int, int] = (W, H)
) -> list[np.ndarray]:
    """Every frame of a panning game: frame k shows the pattern from x = (width / 4) * (k / fps)."""
    width, height = size
    pan = width / 4  # pixels per second
    count = round(seconds * fps)
    canvas = noise_field(seed, width + int(pan * seconds) + 2, height)
    starts = [round(pan * k / fps) for k in range(count)]
    return [canvas[:, x : x + width].copy() for x in starts]


def run_ffmpeg(*args: object) -> None:
    subprocess.run([ffmpeg_exe(), "-nostdin", "-y", "-v", "error", *map(str, args)], check=True)


def write_frames(path: Path, frames: Sequence[np.ndarray], fps: float, *extra: object) -> Path:
    """Encode BGR frames as an H.264 mp4 (keyframe every 2 s, like a phone). `extra` = more ffmpeg options."""
    height, width = frames[0].shape[:2]
    command = [
        ffmpeg_exe(), "-nostdin", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", str(max(1, round(2 * fps))),
        *map(str, extra), str(path),
    ]  # fmt: skip
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    for frame in frames:
        process.stdin.write(np.ascontiguousarray(frame).tobytes())
    process.stdin.close()
    assert process.wait() == 0, f"ffmpeg could not write {path}"
    return path


def make_game(
    path: Path, seed: int = 1, seconds: float = SECONDS, fps: float = FPS, size: tuple[int, int] = (W, H)
) -> Path:
    """A panning game film with quiet crowd noise (so reels and source segments have sound)."""
    silent = write_frames(path.with_name(f"silent-{path.name}"), game_frames(seed, seconds, fps, size), fps)
    run_ffmpeg(
        "-i", silent, "-f", "lavfi", "-i", f"anoisesrc=d={seconds}:c=pink:r=44100:a=0.05:seed=7",
        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest", path,
    )  # fmt: skip
    silent.unlink()
    return path


def transform(src: Path, dst: Path, *args: object, before_input: Sequence[object] = ()) -> Path:
    """ffmpeg [before_input] -i src [args] dst: re-encode, shrink, mirror, trim..."""
    run_ffmpeg(*before_input, "-i", src, *args, dst)
    return dst


def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def streams(path: Path) -> list[str]:
    """The "Stream #0:0: Video: h264 ..." lines ffmpeg prints about a file."""
    report = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True)
    lines = report.stderr.decode(errors="replace").splitlines()
    return [line.strip() for line in lines if line.strip().startswith("Stream #")]


# --- Making reels through the API ---


def upload(client: TestClient, path: Path) -> str:
    with open(path, "rb") as f:
        response = client.post("/api/videos", files={"file": (path.name, f, "video/mp4")})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def write_plays(store: storage.Storage, video_id: str, plays: dict[str, tuple[float, float]] = PLAYS) -> None:
    """Pretend Milestone 4 found these plays (reels_api reads created_at and each play's id, start, end)."""
    rows = [
        {"id": play_id, "start": start, "end": end, "status": "approved"}
        for play_id, (start, end) in plays.items()
    ]
    store.write_json(
        f"videos/{video_id}/plays.json",
        {"video_id": video_id, "created_at": "2026-12-20T09:00:00Z", "plays": rows},
    )


def make_reel(client: TestClient, store: storage.Storage, video_id: str, play_ids: list[str]) -> dict:
    """Render a reel (jobs run inline in tests) and return its saved reel.json (which includes the badge)."""
    response = client.post(f"/api/videos/{video_id}/reels", json={"player": PLAYER, "play_ids": play_ids})
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "done", response.json()
    return store.read_json(f"reels/{response.json()['reel_id']}/reel.json")


@contextmanager
def client_for(store: storage.Storage) -> Iterator[TestClient]:
    """An API client that uses `store`, with background jobs finishing inside the request."""
    storage.set_storage(store)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(jobs, "RUN_INLINE", True)
            patch.setattr(jobs, "MIN_SAVE_INTERVAL_S", 0.0)
            with TestClient(app) as client:
                yield client
    finally:
        storage.set_storage(None)


# --- One signed game, built once for the whole test run and shared by the M5 spec test files ---

_built: dict[str, object] = {}


def _once(name: str, build: Callable[[], object]) -> object:
    """Build something slow once per test run. A failed build is remembered too (not retried per test)."""
    if name not in _built:
        try:
            _built[name] = build()
        except Exception as exc:
            _built[name] = exc
    value = _built[name]
    if isinstance(value, Exception):
        pytest.fail(f"Building the shared Milestone 5 test reels failed: {value!r}")
    return value


def plain_game(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The panning game film (seed 1), made once."""
    return _once("game", lambda: make_game(tmp_path_factory.mktemp("m5-game") / "game.mp4", seed=1))


def other_game(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A different game: another random pattern (seed 2), same size, rate and length."""
    return _once("other", lambda: make_game(tmp_path_factory.mktemp("m5-other") / "other.mp4", seed=2))


def signed_game(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """The game uploaded, reel A (p1, p2) and reel B (p3) rendered and signed, verify pages fetched."""
    game, other = plain_game(tmp_path_factory), other_game(tmp_path_factory)
    return _once("signed", lambda: _build_signed(tmp_path_factory.mktemp("m5-signed"), game, other))


def _build_signed(folder: Path, game: Path, other: Path) -> SimpleNamespace:
    store = storage.LocalStorage(folder / "storage")
    with client_for(store) as client:
        video_id = upload(client, game)
        write_plays(store, video_id)
        reels, verify, paths = {}, {}, {}
        for name, play_ids in (("a", ["p1", "p2"]), ("b", ["p3"])):
            reels[name] = make_reel(client, store, video_id, play_ids)
            reel_id = reels[name]["reel_id"]
            response = client.get(f"/api/verify/{reel_id}")
            assert response.status_code == 200, response.text
            verify[name] = response.json()
            paths[name] = folder / f"reel-{name}.mp4"
            paths[name].write_bytes(client.get(f"/api/reels/{reel_id}/reel.mp4").content)
        meta = client.get(f"/api/videos/{video_id}").json()
        public = client.get("/api/public-key").json()
    return SimpleNamespace(
        folder=folder, store=store, game=game, other=other, video_id=video_id, meta=meta,
        reels=reels, verify=verify, paths=paths, public=public,
    )  # fmt: skip


# --- Checking signatures the way an outsider would: only `cryptography`, `json` and `base64` ---


def public_key_from(value: object) -> Ed25519PublicKey:
    """Accept the public key as base64 of the raw 32 bytes, as PEM text, or as a /api/public-key dict."""
    if isinstance(value, dict):
        value = value.get("public_key") or value.get("public_key_pem")
    assert isinstance(value, str), f"no public key in {value!r}"
    if value.lstrip().startswith("-----BEGIN"):
        key = serialization.load_pem_public_key(value.encode())
        assert isinstance(key, Ed25519PublicKey)
        return key
    return Ed25519PublicKey.from_public_bytes(base64.b64decode(value))
