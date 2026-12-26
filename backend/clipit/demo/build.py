"""Build the demo: draw the game, then do everything a real athlete would do on the website.

Nothing here is faked. The film gets its SHA-256 like any upload, the real YOLO model looks for people,
the real tracker follows number 10, and the reel is cut and signed by the same functions the website's
buttons call. If one of those steps breaks, the demo breaks too, and that is what we want from a demo.
"""

from __future__ import annotations

import logging
import secrets
import shutil
import time
from collections.abc import Callable

from .. import jobs, plays_api, reel_check, reels_api, signing, track_api, videos
from ..errors import FriendlyError
from ..geometry import iou
from ..hashing import sha256_file
from ..manifest import load_signed
from ..media import probe_video
from ..scratch import scratch_dir
from ..storage import Storage
from . import samples
from .film import draw_film
from .story import ADDED_PLAY, FPS, GAME, YOU, Story, stage

logger = logging.getLogger(__name__)

DEMO_KEY = "demo/demo.json"
PLAYER = {"name": "Jordan Rivera", "number": "10", "position": "Forward", "grad_year": 2028}
PICK_AT = 2.0  # the second at which we "tap" on number 10
CLIPS = 3
MIN_TRACK_RIGHT = 0.95  # the box has to be on number 10 in at least this share of the frames
Say = Callable[[str], None]


def sample_key(name: str) -> str:
    return f"demo/{name}.mp4"


def saved_demo(store: Storage) -> dict | None:
    """The finished demo's record, or None if `make demo` hasn't been run (or its files are gone)."""
    if not store.exists(DEMO_KEY):
        return None
    demo = store.read_json(DEMO_KEY)
    files = [
        reels_api.reel_key(demo["reel_id"], "manifest.sig"),
        *(sample_key(name) for name in demo["samples"]),
    ]
    return demo if all(store.exists(key) for key in files) else None


def _add_film(store: Storage, story: Story, say: Say) -> dict:
    """Draw the film straight into storage and give it the same record an upload gets."""
    meta = {"id": secrets.token_hex(6), "filename": "demo-game.mp4"}
    with scratch_dir(store, "clipit-demo-") as folder:
        drawn = folder / "game.mp4"
        draw_film(story, drawn, lambda done: say(f"Drawing the game... {done:.0%}"))
        with drawn.open("rb") as src, store.open_write(videos.source_key(meta)) as dst:
            shutil.copyfileobj(src, dst)
    film = store.local_path(videos.source_key(meta))
    return videos.save_film_record(store, meta, sha256_file(film), film.stat().st_size, probe_video(film))


def _tap_on_you(store: Storage, meta: dict, story: Story) -> None:
    """Pick the box that is number 10. We know where number 10 is: we drew them."""
    found = videos.people_at(store, meta, PICK_AT)
    you = stage(story).box(YOU, round(PICK_AT * FPS))
    corners = [(box["x1"], box["y1"], box["x2"], box["y2"]) for box in found["boxes"]]
    best = max(range(len(corners)), key=lambda n: iou(corners[n], you), default=None)
    if best is None or iou(corners[best], you) < 0.3:
        raise FriendlyError("The person detector couldn't find number 10 in the demo game.")
    choice = videos.SelectionRequest(t=PICK_AT, box_id=found["boxes"][best]["id"])
    videos.select_player(meta["id"], choice)


def _wait_for(store: Storage, video_id: str, job: str, say: Say) -> None:
    """Watch a background job until it's done, the way the website's progress bar does."""
    while True:
        record = jobs.read_job(video_id, job, store)
        if record["status"] == jobs.ERROR:
            raise FriendlyError(record["error"])
        if record["status"] == jobs.DONE:
            return
        say(f"{record['message']} {record['progress']:.0%}")
        time.sleep(0.5)


def _check_track(store: Storage, video_id: str, story: Story) -> None:
    """Compare the tracker with the truth. Only the demo can do this: for a real game nobody knows it."""
    staged = stage(story)
    points = store.read_json(f"{videos.video_folder(video_id)}/track.json")["points"]
    right = 0
    for point in points:
        if point["box"] is None:
            continue
        frame = min(round(point["t"] * FPS), staged.frames - 1)
        closest = max(staged.actors, key=lambda name: iou(staged.box(name, frame), point["box"]))
        right += closest == YOU
    if right < MIN_TRACK_RIGHT * len(points):
        raise FriendlyError(f"The tracker lost number 10 in the demo ({right} of {len(points)} frames right)")


def _keep_best_plays(video_id: str) -> list[str]:
    """Say "Keep" to the top plays. Returns their ids in the order they happened in the game."""
    found = plays_api.get_plays(video_id)["plays"]  # best first
    best = sorted(found[:CLIPS], key=lambda play: play["start"])
    for play in best:
        plays_api.change_play(video_id, play["id"], plays_api.PlayChange(status="approved"))
    return [play["id"] for play in best]


def _add_samples(store: Storage, reel: dict, added: Story) -> None:
    """Make the copies people can try, and make sure the checker says the right thing about each one."""
    manifest, _signature = load_signed(store, reel["reel_id"])
    reel_mp4 = store.local_path(reels_api.reel_key(reel["reel_id"], "reel.mp4"))
    with scratch_dir(store, "clipit-demo-") as folder:
        for name, path in samples.make_samples(reel, reel_mp4, folder, added).items():
            result = reel_check.check_file(path, [(manifest, True)], sha256=sha256_file(path), chosen=True)[1]
            if result["verdict"] != samples.EXPECTED[name]:
                logger.error("Demo copy %s: %s", name, result["summary"])
                raise FriendlyError(f'The checker gave the wrong answer for the demo copy "{name}".')
            with path.open("rb") as src, store.open_write(sample_key(name)) as dst:
                shutil.copyfileobj(src, dst)


def build_demo(store: Storage, say: Say, story: Story = GAME, added: Story = ADDED_PLAY) -> dict:
    """Do the whole thing. demo.json is written last, so a half-built demo never shows up on the website."""
    signing.load_or_create_key(store)
    meta = _add_film(store, story, say)
    video_id = meta["id"]
    _tap_on_you(store, meta, story)
    track_api.start_tracking(video_id)
    _wait_for(store, video_id, "track", say)
    _check_track(store, video_id, story)
    plays_api.start_finding_plays(video_id)
    _wait_for(store, video_id, "plays", say)
    play_ids = _keep_best_plays(video_id)
    order = {"player": PLAYER, "play_ids": play_ids, "blur_others": True}  # what the website sends by default
    reel_id = reels_api.create_reel(video_id, order)["reel_id"]
    _wait_for(store, video_id, "reel", say)
    say("Making copies to check...")
    _add_samples(store, store.read_json(reels_api.reel_key(reel_id)), added)
    demo = {"video_id": video_id, "reel_id": reel_id, "samples": list(samples.EXPECTED)}
    store.write_json(DEMO_KEY, demo)
    return demo
