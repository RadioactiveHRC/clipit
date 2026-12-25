"""Milestone 5 (builder's tests): the checker's logic, on made-up hash timelines.

No video is decoded here: an Upload is just "frame k is shown at k/fps and has hash H". The "film" is a
row of random 64-bit hashes (two random hashes differ in about 32 bits, far above the threshold), so
every moment is unmistakable and each test controls exactly what the copy contains. The title card is
one hash plus a little 64 x 64 picture (title_card.py compares those pictures).
"""

from dataclasses import dataclass

import numpy as np
import pytest

from clipit import reel_check, signed_reel
from clipit.fingerprint import MATCH_THRESHOLD, phash_hex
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
    pictures = {k: frame.picture for k, frame in enumerate(frames) if isinstance(frame, Card)}
    times = np.arange(len(frames)) / fps
    return Upload(
        times, {box_of(MASK): np.array(hashes, dtype=np.uint64)}, len(frames) / fps, 640, 360, sha, 1 / fps,
        pictures,
    )  # fmt: skip


def check(frames: list, manifest=None, **kwargs) -> dict:
    return reel_check.check_upload(upload_of(frames, **kwargs), manifest or make_manifest())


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


# --- Copies that check out ---


def test_the_reel_itself():
    result = check(reel_frames(), sha="reel-sha")
    assert result["verdict"] == "verified" and result["exact_copy"] is True and result["unexplained"] == []
    assert [(c["found_start"], c["found_end"]) for c in result["clips"]] == [(3.0, 8.0), (8.0, 12.0)]
    assert [(c["checked"], c["passed"]) for c in result["clips"]] == [(11, 11), (9, 9)]
    assert result["threshold"] == MATCH_THRESHOLD and result["reel_id"] == "abcdefghij"
    assert result["upload"] == {"duration": 12.0, "width": 640, "height": 360}
    assert result["player"] == PLAYER  # whose reel this is, from the signed manifest
    assert result["title_card"] == {"status": "match", "start": 0.0, "end": 3.0}


def test_a_copy_a_few_bits_off_everywhere_still_matches():
    assert check([nudge(frame, 4) for frame in reel_frames()])["verdict"] == "verified"
    # Every frame 5+ bits off is what the same fixed camera a moment later looks like: not the clip.
    assert check([nudge(frame, 5) for frame in reel_frames()])["verdict"] == "not_found"


def test_a_few_blurred_frames_still_match():
    frames = reel_frames()
    for k in (40, 70, 95):  # single frames, far apart: re-encoding blur, not an edit
        frames[k] = nudge(frames[k], MATCH_THRESHOLD + 6)
    assert check(frames)["verdict"] == "verified"


def test_a_copy_one_frame_late_still_matches():
    frames = reel_frames()
    late = frames[:40] + [frames[39]] + frames[40:]  # a repeated frame: everything after is 0.1 s later
    result = check(late)
    assert result["verdict"] == "verified", result


def test_a_re_encoded_title_card_still_matches():
    duller = (CARD_PICTURE * 0.8 + 20).astype(np.uint8)  # less contrast, a bit brighter
    frames = [Card(nudge(CARD.hash, 4), duller)] * TITLE + reel_frames()[TITLE:]
    result = check(frames)
    assert result["verdict"] == "verified" and result["title_card"]["status"] == "match"


def test_without_the_title_card():
    result = check(reel_frames()[TITLE:])
    assert result["verdict"] == "verified" and result["unexplained"] == []
    assert [c["found_start"] for c in result["clips"]] == [0.0, 5.0]
    assert result["title_card"] == {"status": "cut", "start": None, "end": None}


def test_one_clip_on_its_own_is_partial():
    result = check(FILM[200:240])
    assert statuses(result) == ["missing", "match"] and result["verdict"] == "partial"
    assert result["clips"][0]["found_start"] is None and result["unexplained"] == []
    assert "1 of the 2 clips" in result["summary"]


def test_clips_in_another_order_are_each_still_found():
    frames = [CARD] * TITLE + FILM[200:240] + FILM[50:100]
    result = check(frames)
    assert result["verdict"] == "verified"
    assert [c["found_start"] for c in result["clips"]] == [7.0, 3.0]


@pytest.mark.parametrize("cut", [1, 2, 3, 4, 5, 6])
def test_a_few_frames_trimmed_off_either_end(cut):
    """A clip cut short by the file's start or end is never "altered": its frames are real. Up to
    0.3 s (3 frames at 10 fps) is rounding (a re-encoder often drops a last frame); more is "trimmed"."""
    expected = "match" if cut <= 3 else "trimmed"
    end = check(reel_frames()[:-cut])
    assert statuses(end) == ["match", expected] and end["unexplained"] == []
    assert end["verdict"] == ("verified" if cut <= 3 else "partial")
    start = check(FILM[50 + cut : 100])  # clip 0 on its own, its first frames cut off
    first = start["clips"][0]
    # (4 frames can also read as 3 at the start and 1 at the end: there is one frame of slack.)
    assert first["status"] == expected or (cut == 4 and first["status"] == "match")
    assert first["found_start"] == 0.0 and first["altered_at"] == [] and start["unexplained"] == []
    assert start["verdict"] == "partial"  # clip 1 is missing


def test_an_excerpt_that_starts_a_moment_before_its_clip():
    """Cut a little early, an excerpt of clip 1 starts with the last 0.4 s of clip 0: still real."""
    for frames in (FILM[96:100] + FILM[200:240], FILM[50:100] + FILM[200:204]):
        result = check(frames)
        assert result["verdict"] == "partial" and result["unexplained"] == [], result
        assert sorted(statuses(result)) == ["match", "trimmed"]


# --- Copies that don't ---


def test_a_segment_pushed_into_a_clip_is_found_where_it_is():
    frames = reel_frames()
    spliced = frames[:57] + FOREIGN[40:55] + frames[57:]  # 1.5 s of other video at 5.7 s (clip 0, 2.7 s in)
    result = check(spliced)
    assert result["verdict"] == "altered"
    first, second = result["clips"]
    assert first["status"] == "altered" and first["found_start"] == 3.0 and first["altered_at"] == [5.7]
    assert second["status"] == "match" and second["found_start"] == 9.5  # pushed 1.5 s later
    assert result["unexplained"] == [[5.7, 7.2]]  # exactly the footage that was pushed in


def test_a_cut_inside_a_clip_is_found_where_it_is():
    frames = reel_frames()
    result = check(frames[:50] + frames[60:])  # 1 s of clip 0 (2-3 s into it) cut out
    first, second = result["clips"]
    assert first["status"] == "altered" and first["altered_at"] == [5.0]
    assert second["status"] == "match" and second["found_start"] == 7.0
    assert result["verdict"] == "altered" and result["unexplained"] == []


def test_a_foreign_segment_between_clips_is_unexplained():
    frames = reel_frames()
    result = check(frames[:80] + FOREIGN[60:80] + frames[80:])
    assert statuses(result) == ["match", "match"] and result["verdict"] == "altered"
    assert result["unexplained"] == [[8.0, 10.0]]
    assert "aren't part of the signed reel" in result["summary"]


@pytest.mark.parametrize("seconds", [0.2, 0.3, 0.45])
@pytest.mark.parametrize("where", [TITLE, 80, 120])  # after the title card, between clips, at the end
def test_short_inserts_are_caught(where, seconds):
    """At 30 frames a second, 0.15 s of other footage is already too much to be rounding."""
    count = round(seconds * 30)
    frames = at_30_fps(reel_frames())
    result = check(frames[: where * 3] + FOREIGN[:count] + frames[where * 3 :], fps=30)
    assert result["verdict"] == "altered", result
    assert statuses(result) == ["match", "match"] and len(result["unexplained"]) == 1
    start, end = result["unexplained"][0]
    assert start == pytest.approx(where / FPS, abs=0.1) and end - start == pytest.approx(seconds, abs=0.1)


def test_one_glitched_frame_is_rounding():
    frames = at_30_fps(reel_frames())
    assert check(frames[:240] + FOREIGN[:1] + frames[240:], fps=30)["verdict"] == "verified"


def test_one_bad_moment_is_caught_at_its_time():
    frames = reel_frames()
    for k in (64, 65, 66):  # 6.4-6.6 s: the stored point at 6.5 s and both its neighbors
        frames[k] = FOREIGN[k]
    result = check(frames)
    assert result["verdict"] == "altered" and result["clips"][0]["altered_at"] == [6.4]
    assert result["clips"][0]["passed"] == result["clips"][0]["checked"] - 1


def test_frames_replaced_between_checkpoints_are_caught():
    """Every frame counts, not just the half-second points published in the manifest."""
    frames = reel_frames()
    for k in range(TITLE, TITLE + 50):
        if (k - TITLE) % 5 in (2, 3):  # keep each checkpoint and its neighbors, replace the rest
            frames[k] = FOREIGN[k]
    result = check(frames)
    first = result["clips"][0]
    assert first["passed"] == first["checked"]  # every published checkpoint still matches...
    assert first["status"] == "altered" and result["verdict"] == "altered"  # ...but the clip doesn't


def test_extra_footage_at_the_end_is_unexplained():
    result = check(reel_frames() + FOREIGN[:20])
    assert result["verdict"] == "altered" and result["unexplained"] == [[12.0, 14.0]]


def test_a_title_card_from_another_reel_is_not_verified():
    """Another athlete's card looks alike to a phash (same layout), but its picture differs."""
    frames = [Card(nudge(CARD.hash, 3), RENAMED)] * TITLE + reel_frames()[TITLE:]
    result = check(frames)
    assert statuses(result) == ["match", "match"] and result["verdict"] == "altered"
    assert result["title_card"] == {"status": "changed", "start": 0.0, "end": 3.0}
    assert "title card" in result["summary"] and result["unexplained"] == []


def test_footage_in_place_of_the_title_card_is_unexplained():
    result = check(FOREIGN[:TITLE] + reel_frames()[TITLE:])
    assert statuses(result) == ["match", "match"] and result["verdict"] == "altered"
    assert result["title_card"]["status"] == "cut" and result["unexplained"] == [[0.0, 3.0]]


def test_a_different_video_is_not_found():
    result = check(FOREIGN[:99])
    assert result["verdict"] == "not_found" and statuses(result) == ["missing", "missing"]
    assert all(c["found_start"] is None and c["altered_at"] == [] for c in result["clips"])


def test_a_bad_signature_is_said_first():
    result = reel_check.check_upload(upload_of(reel_frames()), make_manifest(), signature_valid=False)
    assert result["verdict"] == "verified" and result["signature_valid"] is False
    assert "signature" in result["summary"] and "can't be trusted" in result["summary"]


# --- The pieces ---


def test_ties_go_to_the_shift_closest_to_the_previous_clip():
    """Clip 1 shows the very same film as clip 0 (a replay): it is found in its own place."""
    replay = make_manifest(clips=[(50, 50), (50, 50)])
    frames = [CARD] * TITLE + FILM[50:100] + FILM[50:100]
    result = check(frames, replay)
    assert [c["found_start"] for c in result["clips"]] == [3.0, 8.0] and result["verdict"] == "verified"


@pytest.mark.parametrize(
    "explained, expected",
    [
        ([(0.0, 3.0), (3.0, 8.0), (8.0, 12.0)], []),
        ([(0.0, 3.0), (3.0, 8.0), (8.1, 12.0)], []),  # 0.1 s is rounding, not tampering
        ([(0.0, 3.0), (3.0, 8.0), (8.2, 12.0)], [[8.0, 8.2]]),
        ([(5.0, 12.0)], [[0.0, 5.0]]),
        ([(0.0, 5.0)], [[5.0, 12.0]]),
        ([], [[0.0, 12.0]]),
    ],
)
def test_unexplained_ranges(explained, expected):
    assert reel_check.unexplained_ranges(12.0, explained, shortest=0.15) == expected


def test_what_counts_as_rounding():
    assert reel_check.min_unexplained(1 / 30) == 0.15 and reel_check.min_unexplained(0.1) == pytest.approx(
        0.3
    )


@pytest.mark.parametrize(
    "found, unexplained, title, verdict",
    [
        (["match", "match"], [], "match", "verified"),
        (["match", "missing"], [], "cut", "partial"),
        (["match", "trimmed"], [], "match", "partial"),
        (["match", "missing"], [[0, 1]], "match", "altered"),
        (["altered", "match"], [], "match", "altered"),
        (["match", "match"], [], "changed", "altered"),
        (["missing", "missing"], [[0, 9]], "cut", "not_found"),
    ],
)
def test_verdicts(found, unexplained, title, verdict):
    assert reel_check.decide(found, unexplained, title) == verdict


@pytest.mark.parametrize(
    "damage",
    [
        lambda m: m.pop("clips"),
        lambda m: m["reel"]["frame_phashes"][0].__setitem__(0, "not hex"),
        lambda m: m["reel"]["frame_phashes"][1].pop(),  # fewer hashes than the clip has frames
        lambda m: m["reel"]["frame_phashes"].pop(),
        lambda m: m["reel"].pop("badge"),
        lambda m: m["reel"].pop("title_card"),
        lambda m: m["reel"]["title_card"].update(picture="bm9wZQ=="),
        lambda m: m["reel"].update(fps=0),
        lambda m: m["reel"].update(fps="nan"),
        lambda m: m["clips"][0].update(frames=[]),
        lambda m: m.update(clips="nope"),
    ],
)
def test_a_damaged_manifest_is_refused(damage):
    manifest = make_manifest()
    damage(manifest)
    with pytest.raises(signed_reel.BadManifest):
        signed_reel.read_manifest(manifest)


def test_best_match():
    a = make_manifest(reel_sha="sha-a", reel_id="aaaaaaaaaa")
    b = make_manifest(clips=[(200, 40)], reel_sha="sha-b", reel_id="bbbbbbbbbb")  # B = clip 1 of A only
    assert reel_check.best_match(upload_of(reel_frames()), [b, a]) is a
    assert reel_check.best_match(upload_of([CARD] * TITLE + FILM[200:240]), [a, b]) is b  # B explains it all
    assert reel_check.best_match(upload_of(FOREIGN[:50]), [a, b]) is None
    assert reel_check.best_match(upload_of(FOREIGN[:50], sha="sha-b"), [a, b]) is b  # the exact file
    assert reel_check.best_match(upload_of(reel_frames()), [{"broken": True}, a]) is a


def test_best_match_prefers_the_reel_with_more_whole_clips():
    """Two athletes' reels share plays; a copy of A cut short still matches A, not B."""
    a = make_manifest(clips=[(50, 50), (200, 40), (300, 40)], reel_id="aaaaaaaaaa")
    b = make_manifest(clips=[(300, 40), (50, 50)], reel_id="bbbbbbbbbb")
    frames = [CARD] * TITLE + FILM[50:100] + FILM[200:240] + FILM[300:320]  # A, cut 2 s into clip 2
    assert reel_check.best_match(upload_of(frames), [b, a]) is a
