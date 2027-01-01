"""Milestone 5 (builder's tests): a second swapped for another second of the SAME film (moments.py).

The film here is the hardest kind: the camera never moves and the players are small. Every frame has nearly
the same phash, so only WHERE the players are tells one moment from another.
"""

import math
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from clipit import moments, reel_check, reel_judge, signed_reel, storage, upload_frames
from clipit.manifest import read_clip
from tests import m5_spec_helpers as m5
from tests.m5_timelines import make_manifest

FPS, TITLE = 10, 30  # the reel: a title card (30 frames), then two clips of 6 s (60 frames each)
PLAYS = {"p1": (2.0, 8.0), "p2": (12.0, 18.0)}
COLORS = [(40, 40, 220), (220, 90, 30), (240, 240, 240), (30, 30, 30)]


def film_frames() -> list[np.ndarray]:
    """30 s of eight players, 12 x 30 pixels each, who all run up and down the field at their own pace."""
    field, frames = m5.noise_field(seed=4, width=640, height=360), []
    for k in range(30 * FPS):
        frame, t = field.copy(), k / FPS
        for n in range(8):
            x = 300 + 270 * math.sin(0.25 * t * (1 + 0.23 * n) + 1.7 * n)
            y = 160 + 110 * math.sin(0.2 * t * (1 + 0.31 * n) + 2.9 * n)
            cv2.rectangle(frame, (int(x), int(y)), (int(x) + 12, int(y) + 30), COLORS[n % 4], -1)
        frames.append(frame)
    return frames


@pytest.fixture(scope="module")
def still(tmp_path_factory) -> SimpleNamespace:
    """A signed reel cut from the still-camera film, with the frames of both."""
    folder = tmp_path_factory.mktemp("m5-moments")
    film = m5.write_frames(folder / "film.mp4", film_frames(), FPS)
    store = storage.LocalStorage(folder / "storage")
    with m5.client_for(store) as client:
        video_id = m5.upload(client, film)
        m5.write_plays(store, video_id, PLAYS)
        reel_id = m5.make_reel(client, store, video_id, ["p1", "p2"])["reel_id"]
        manifest = client.get(f"/api/verify/{reel_id}").json()["manifest"]
        path = folder / "reel.mp4"
        path.write_bytes(client.get(f"/api/reels/{reel_id}/reel.mp4").content)
    return SimpleNamespace(
        manifest=manifest, path=path, reel=m5.read_frames(path), film=m5.read_frames(film)
    )  # fmt: skip


def check_frames(still, frames, tmp_path, *extra) -> dict:
    return reel_check.check_video(m5.write_frames(tmp_path / "copy.mp4", frames, FPS, *extra), still.manifest)


# --- Swaps that used to pass ---


@pytest.mark.parametrize("film_frame", [45, 65, 250], ids=["1 s earlier", "1 s later", "far away"])
def test_one_second_swapped_for_another_moment_of_the_film_is_caught(still, tmp_path, film_frame):
    """Clip 1 is film frames 20-79. Its frames 35-44 (film 55-64, reel 6.5-7.5 s) get another second."""
    frames = list(still.reel)
    frames[TITLE + 35 : TITLE + 45] = still.film[film_frame : film_frame + 10]
    result = check_frames(still, frames, tmp_path)
    assert result["verdict"] == "altered"
    assert [clip["status"] for clip in result["clips"]] == ["altered", "match"]
    assert all(6.4 <= time <= 7.5 for time in result["clips"][0]["altered_at"])


def test_a_whole_clip_swapped_for_another_stretch_of_the_film_is_caught(still, tmp_path):
    frames = [*still.reel[:TITLE], *still.film[230:290], *still.reel[TITLE + 60 :]]
    assert check_frames(still, frames, tmp_path)["verdict"] == "altered"


def test_an_edit_of_a_trimmed_copy_is_caught(still, tmp_path):
    """Only clip 2, without the card, and its third second comes from somewhere else in the film."""
    frames = still.reel[TITLE + 60 :]
    frames[20:30] = still.film[60:70]
    assert check_frames(still, frames, tmp_path)["verdict"] in ("altered", "not_found")


def test_a_last_picture_of_another_moment_that_stays_on_screen_is_caught(still, tmp_path):
    """One wrong frame is a glitch. But if the sound goes on for 5 s, people see it for 5 s."""
    signed = signed_reel.read_manifest(still.manifest)

    def check_ending(last) -> str:
        copied = m5.write_frames(tmp_path / "copy.mp4", [*still.reel[:-1], last], FPS)
        titles = [(signed.mask, signed.title_phash)]
        upload = replace(upload_frames.hash_upload(copied, [signed.mask], titles=titles), held=5.0)
        return reel_judge.check_upload(upload, still.manifest)["verdict"]

    assert check_ending(still.reel[-1]) == "verified"  # the right picture may stay: that hides nothing
    assert check_ending(still.film[250]) == "altered"


def test_another_moment_between_the_frames_of_a_fast_copy_is_caught(still, tmp_path):
    """Three times as many frames, and only the middle one of every three is from somewhere else."""
    frames = [frame for frame in still.reel for _ in range(3)]
    for k in range(20, 40):
        frames[3 * (TITLE + k) + 1] = still.film[200 + k]
    copied = m5.write_frames(tmp_path / "copy.mp4", frames, 3 * FPS)
    assert reel_check.check_video(copied, still.manifest)["clips"][0]["status"] == "altered"


def test_a_reel_signed_before_there_were_tiny_pictures_is_checked_the_old_way(still, tmp_path):
    """Its record never changes, so the checker can only compare what was signed back then."""
    old = deepcopy(still.manifest)
    del old["reel"]["moments"]
    assert reel_check.check_video(still.path, old)["verdict"] == "verified"
    frames = [*still.reel[:TITLE], *still.film[230:290], *still.reel[TITLE + 60 :]]
    copied = m5.write_frames(tmp_path / "copy.mp4", frames, FPS)
    assert reel_check.check_video(copied, old)["verdict"] == "verified"  # (an honest limit, see the README)


# --- Honest copies still pass ---


@pytest.mark.parametrize(
    "how",
    [
        ("-vf", "scale=320:180", "-crf", "33"),
        ("-vf", "fps=5"),
        ("-vf", "fps=60"),
        ("-vf", "eq=gamma=1.3:contrast=1.15"),
    ],
    ids=["small and blocky", "5 fps", "60 fps", "brighter"],
)
def test_honest_copies_still_match(still, tmp_path, how):
    copied = m5.transform(still.path, tmp_path / "copy.mp4", *how)
    result = reel_check.check_video(copied, still.manifest)
    assert result["verdict"] == "verified" and result["unexplained"] == []


def test_a_trimmed_copy_is_cut_short_not_altered(still, tmp_path):
    """Starts 1.3 s into the first clip: the rest of it is still the right moment."""
    result = check_frames(still, still.reel[TITLE + 13 :], tmp_path)
    assert result["verdict"] == "partial"
    assert [clip["status"] for clip in result["clips"]] == ["trimmed", "match"]


def test_a_small_logo_changes_every_frame_the_same_way(still, tmp_path):
    logo = "drawbox=x=20:y=330:w=30:h=16:color=white:t=fill"
    copied = m5.transform(still.path, tmp_path / "copy.mp4", "-vf", logo)
    result = reel_check.check_video(copied, still.manifest)
    # (A logo on the title card is another question: test_m5_title_card.py.)
    assert [clip["status"] for clip in result["clips"]] == ["match", "match"]


@pytest.mark.parametrize("card", [True, False], ids=["with the card", "without the card"])
def test_one_clip_alone_is_not_mixed_up_with_the_other(still, tmp_path, card):
    """Both clips have the same field behind the players. Each must still be found as itself."""
    frames = [*still.reel[: TITLE if card else 0], *still.reel[TITLE + 60 :]]
    result = check_frames(still, frames, tmp_path)
    assert result["verdict"] == "partial"
    assert [clip["status"] for clip in result["clips"]] == ["missing", "match"]


def test_clips_in_another_order_are_each_still_real(still, tmp_path):
    frames = [*still.reel[:TITLE], *still.reel[TITLE + 60 :], *still.reel[TITLE : TITLE + 60]]
    result = check_frames(still, frames, tmp_path)
    assert result["verdict"] == "verified"
    assert [clip["found_start"] for clip in result["clips"]] == pytest.approx([9.0, 3.0], abs=0.15)


def test_a_copy_too_bad_to_tell_is_never_called_altered(still, tmp_path):
    copied = m5.transform(still.path, tmp_path / "copy.mp4", "-vf", "scale=128:72", "-crf", "48")
    assert reel_check.check_video(copied, still.manifest)["verdict"] in ("verified", "partial", "unclear")


# --- The signed pictures ---


def test_the_record_has_a_picture_of_every_tenth_of_a_second(still):
    signed = still.manifest["reel"]["moments"]
    assert (signed["size"], signed["every_frames"]) == (16, 1)  # (this film has 10 frames a second)
    for text, (start, _) in zip(signed["pictures"], PLAYS.values(), strict=True):
        pictures = moments.pictures_from_text(text)
        assert pictures.shape == (60, 16, 16)
        for k in (0, 31, 59):
            film = cv2.cvtColor(still.film[round(start * FPS) + k], cv2.COLOR_BGR2GRAY)
            film = cv2.resize(film, (16, 16), interpolation=cv2.INTER_AREA)
            assert np.abs(pictures[k].astype(int) - film).max() <= 3


@pytest.mark.parametrize(
    "rate, apart",
    [(Fraction(30), 3), (Fraction(30000, 1001), 3), (Fraction(25), 2), (Fraction(24), 2), (Fraction(15), 1),
     (Fraction(10), 1), (Fraction(5), 1)],
)  # fmt: skip
def test_frames_between_two_pictures(rate, apart):
    assert moments.frames_apart(rate) == apart


@pytest.mark.parametrize(
    "damage",
    [
        lambda m: m.pop("pictures"),
        lambda m: m["pictures"].pop(),  # not every clip has pictures
        lambda m: m["pictures"].__setitem__(0, m["pictures"][0][:-344]),  # a picture too few
        lambda m: m["pictures"].__setitem__(1, "not base64!"),
        lambda m: m["pictures"].__setitem__(1, None),
        lambda m: m.update(every_frames=0),
        lambda m: m.update(every_frames=2),  # then there would be twice as many as there should be
        lambda m: m.update(every_frames="1"),
        lambda m: m.update(every_frames=10**400, pictures=["", ""]),  # too big to divide by
        lambda m: m.update(size=8),
    ],
)
def test_damaged_pictures_are_refused(still, damage):
    manifest = deepcopy(still.manifest)
    damage(manifest["reel"]["moments"])
    with pytest.raises(signed_reel.BadManifest):
        signed_reel.read_manifest(manifest)


def test_a_record_with_a_picture_of_every_third_frame_is_read():
    """Clips of 50 and 40 frames: pictures of frames 0, 3 ... 48 and 0, 3 ... 39."""
    record, blank = make_manifest(), np.zeros((16, 16), np.uint8)
    pictures = [moments.pictures_text([blank] * count) for count in (17, 14)]
    record["reel"]["moments"] = {"size": 16, "every_frames": 3, "pictures": pictures}
    signed = signed_reel.read_manifest(record)
    assert signed.apart == 3 and [len(clip.pictures) for clip in signed.clips] == [17, 14]


def test_a_30_fps_clip_keeps_a_picture_of_frames_0_3_6(tmp_path):
    frames = [np.full((90, 160, 3), 20 * k, np.uint8) for k in range(10)]
    hashes, pictures = read_clip(
        m5.write_frames(tmp_path / "clip.mp4", frames, 30), (0.8, 0.9, 0.15, 0.08), 3
    )
    assert len(hashes) == 10 and [round(picture.mean() / 20) for picture in pictures] == [0, 3, 6, 9]


# --- The rule itself, on made-up pictures (one row of 256 squares each) ---


def running(seconds: float = 6, fps: int = 30) -> np.ndarray:
    """A clip in which everything keeps moving."""
    rng, t = np.random.default_rng(3), np.arange(round(seconds * fps))[:, None] / fps
    return (120 + 20 * np.sin(rng.uniform(1, 4, 256) * t + rng.uniform(0, 7, 256))).astype(np.float32)


def wrong_frames(seen: np.ndarray, film: np.ndarray) -> list[int]:
    """Which frames of a 30 fps copy are another moment. Signed: a picture of every third frame."""
    wrong = moments.another_moment(seen, np.arange(len(seen)), film[::3], 3, fps=30, gap=1 / 30)
    return np.flatnonzero(wrong).tolist()


def test_a_swapped_second_in_a_long_copy_with_a_logo_is_caught(monkeypatch):
    monkeypatch.setattr(moments, "AT_ONCE", 50)  # a long copy is compared in parts
    film = (
        running() + np.linspace(0, 60, 180, dtype=np.float32)[:, None]
    )  # it gets brighter: the sun comes out
    seen = film * 0.9  # the copy is darker, and...
    seen[:, :40] = 255  # ...has a logo over 40 of the 256 squares
    assert wrong_frames(seen, film) == []
    seen[90:120] = seen[10:40]
    assert wrong_frames(seen, film) == list(range(90, 120))


def test_a_copy_that_gets_brighter_for_a_second_is_not_another_moment():
    """An app that keeps adjusting the brightness changes some frames and not others. But nobody moved."""
    film = running()
    seen = film.copy()
    seen[90:120] += 25
    assert wrong_frames(seen, film) == []


def test_brightness_that_goes_up_and_down_hides_nothing():
    film, wave = running(), 25 * np.sin(np.arange(180) * 2 * np.pi / 45)[:, None]
    seen = film.copy()
    seen[90:120] = film[60:90, ::-1]  # the same kind of picture, never in this clip
    assert wrong_frames(seen + wave.astype(np.float32), film) == list(range(90, 120))


def test_a_second_from_outside_the_clip_is_caught_in_a_bad_copy():
    """No other moment of the clip fits it. But it's as far off as a random one, and the rest fits."""
    film, rng = running(), np.random.default_rng(4)
    seen = film + rng.normal(0, 5, film.shape).astype(np.float32)
    seen[90:120] = running()[60:90, ::-1]  # the same kind of picture, never in this clip
    assert wrong_frames(seen, film) == list(range(90, 120))


def test_nothing_is_said_when_nothing_moves():
    """Almost nothing moves here. A few frames look more like an earlier moment, but by far too little."""
    rng = np.random.default_rng(1)
    film = np.cumsum(rng.normal(0, 0.1, (60, 256)), axis=0).astype(np.float32) + 100
    seen = film + rng.normal(0, 0.05, film.shape).astype(np.float32)
    seen[30:34] = film[10:14]
    assert not moments.another_moment(seen, np.arange(60), film, 1, fps=10, gap=0.1).any()


def test_a_swap_in_a_calm_part_is_caught_when_the_camera_turned_before():
    """While the camera turns, everything moves a lot, so random moments of this clip are very far apart. Next
    to that, the calm part's moments hardly differ. But they do, and the rest of the copy fits much better."""
    rng = np.random.default_rng(2)
    turning = np.cumsum(rng.normal(0, 12, (30, 256)), axis=0)  # every picture further from the first
    calm = turning[-1] + np.cumsum(rng.normal(0, 1.5, (30, 256)), axis=0)
    film = np.concatenate([turning, calm]).astype(np.float32)
    seen = film + rng.normal(0, 0.5, film.shape).astype(np.float32)
    frame = np.arange(len(film))
    assert not moments.another_moment(seen, frame, film, 1, fps=10, gap=0.1).any()
    seen[40:45] = seen[50:55]
    wrong = moments.another_moment(seen, frame, film, 1, fps=10, gap=0.1)
    assert np.flatnonzero(wrong).tolist() == [40, 41, 42, 43, 44]
