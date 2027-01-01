"""What a walk through a copy (reel_walk.py) says about it: is every clip there, whole and unchanged?

The clock here ticks once per frame of the signed reel; one tick is a "step". For every step we know
which page of the signed reel the copy shows, or that it shows something else. A step is "wrong" if
- its picture isn't in the signed reel at all, or
- the picture is more than MATCH_THRESHOLD bits away from the page it should be.
EVERY frame of the copy is compared, not only the one on screen at a step, so nothing can hide between
two steps of a 60 frames a second copy.

Honest copies have a wrong frame now and then (heavy compression, a short fade, a frame lost where two
clips meet). So there is ONE allowance for all of that together: up to GLITCH_SECONDS of wrong steps
within GLITCH_WINDOW seconds are forgiven. Anything more is reported.

Each clip is then one of:
    match     all of it is there, in one straight stretch
    trimmed   what is there is real, but its start or end was cut off
    altered   something inside it was cut out, moved or replaced (altered_at says when)
    missing   it isn't in this video
and the whole video is one of:
    verified   every clip matches, and nothing else is in the video
    partial    everything in the video checks out, but clips are missing or cut short, or the title card
               can't be compared (too blurry, or something is drawn over it)
    altered    something was changed or added
    not_found  none of the clips are in it
    unclear    it isn't right, but the whole picture was changed (cropped, filtered, terrible quality), and
               that alone could be the reason. We never accuse anyone when we can't tell.
Only the pictures are compared. The sound is not checked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fingerprint import MATCH_THRESHOLD
from .reel_walk import NOT_IN_REEL, best_walk, on_screen, runs
from .signed_reel import Clip, SignedReel, read_manifest
from .title_card import CHANGED, MATCH, UNCLEAR, compare_cards
from .upload_frames import Upload

# Measured: honest copies (re-encoded, shrunk, other frame rates, untagged colors) have at most 0.13 s of
# wrong steps in a row or close together. The shortest fake insert we could make mean anything was 0.27 s.
GLITCH_SECONDS = 0.15
GLITCH_WINDOW = 2.0
MAX_LISTED = 20  # at most this many times per list
# When even the frames that match are usually this far off, the whole picture was changed: cropped, filtered,
# or squeezed to terrible quality. (Honest copies: 0 to 2. Cropped by 2%, sepia, 320x180 at crf 48: 4 to 6.)
WHOLE_PICTURE_BITS = 4


@dataclass
class Comparison:
    """The copy next to the signed reel. One value per step in every array."""

    page: np.ndarray  # which page of the signed reel is shown (or NOT_IN_REEL)
    different: np.ndarray  # shows a page, but looks different from it
    nothing: np.ndarray  # blank (black, usually): shows nothing, so there is nothing to be fake
    card: np.ndarray  # shows a title card
    changed_card: np.ndarray  # shows a title card that says something else
    unclear_card: np.ndarray  # shows a title card we can't compare
    typical_bits: float  # how far off a matching picture usually is (one number for the whole copy)


# --- Laying the copy next to the signed reel ---


def pages_of(signed: SignedReel) -> tuple[np.ndarray, list[int]]:
    """(the hash of every frame of the signed reel in order, the page each clip starts on)."""
    card_frames = 0 if signed.title_phash is None else signed.clips[0].first
    card = np.full(card_frames, signed.title_phash or 0, dtype=np.uint64)  # a still picture
    pages = np.concatenate([card] + [clip.hashes for clip in signed.clips])
    lengths = [card_frames] + [len(clip.hashes) for clip in signed.clips]
    return pages, [int(start) for start in np.cumsum(lengths)[:-1]]


def bits_off(hashes: np.ndarray, page: np.ndarray, pages: np.ndarray, slack: int) -> np.ndarray:
    """For each picture: how many bits it differs from the page it should be (or one of the `slack` pages
    around it, whichever is closest)."""
    bits = np.full(len(hashes), 64)
    for offset in range(-slack, slack + 1):
        near = np.clip(page + offset, 0, len(pages) - 1)
        bits = np.minimum(bits, np.bitwise_count(hashes ^ pages[near]))
    return bits


def without_repeats(page: np.ndarray, bits: np.ndarray, first_clip_page: int, allowed: float) -> np.ndarray:
    """A part of a clip that shows up twice is in the signed reel only once, so only one showing counts:
    the one that matches better in total (bits: how far off each step is), or the first one if they tie.

    Why not always the first? Added footage of the same spot on the field can look a bit like a clip. If it
    comes before the real clip, it would take the clip's place and the real one would get the blame.
    Up to `allowed` pages may repeat (a copy that shows a frame twice).
    """
    page, taken = page.copy(), np.zeros(int(page.max(initial=0)) + 1, dtype=bool)
    breaks = np.flatnonzero(np.diff(page) != 1) + 1
    stretches = np.split(np.arange(len(page)), breaks)
    for stretch in sorted(stretches, key=lambda steps: (bits[steps] - MATCH_THRESHOLD).sum()):
        stretch = stretch[page[stretch] >= first_clip_page]  # (NOT_IN_REEL and the title card may repeat)
        repeated = stretch[taken[page[stretch]]]
        taken[page[stretch]] = True
        if len(repeated) > allowed:
            page[repeated] = NOT_IN_REEL
    return page


def read_cards(
    upload: Upload, signed: SignedReel, card_frames: list[tuple[int, int]], step_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each step: does a title card show? One with something else on it? One we can't compare?

    card_frames: (step, frame of the copy) for every frame that shows a title card.
    """
    card, changed, unclear = (np.zeros(step_count, dtype=bool) for _ in range(3))
    answers: dict[int, str] = {}  # (a still card is one picture for many frames: compare it once)
    for step, frame in card_frames:
        seen = upload.pictures.get(int(frame))
        if id(seen) not in answers:
            answers[id(seen)] = UNCLEAR if seen is None else compare_cards(seen, signed.title_picture)
        card[step] = True
        changed[step] |= answers[id(seen)] == CHANGED
        unclear[step] |= answers[id(seen)] == UNCLEAR
    return card, changed, unclear


def compare(upload: Upload, signed: SignedReel) -> tuple[Comparison, list[int]]:
    """Walk through the copy and compare every frame. Also returns the page each clip starts on."""
    hashes, fps = upload.hashes_for(signed.mask), signed.fps
    pages, clip_starts = pages_of(signed)
    screen = on_screen(upload.times, upload.duration, upload.gap, fps)
    page, _ = best_walk(hashes[screen], pages, fps)
    slack = max(1, int(np.ceil(upload.gap * fps / 2 - 1e-6)))  # a slow copy shows a frame early or late
    bits = bits_off(hashes[screen], page, pages, slack)
    page = without_repeats(page, bits, clip_starts[0], allowed=GLITCH_SECONDS * fps)
    likes_card = np.zeros(len(hashes), dtype=bool)  # for each frame: does it look like the title card?
    if signed.title_phash is not None:
        likes_card = np.bitwise_count(hashes ^ np.uint64(signed.title_phash)) <= MATCH_THRESHOLD
        page[(page == NOT_IN_REEL) & likes_card[screen]] = 0  # a still picture may be shown a bit longer

    # The last picture may stay on screen for long. If it's where the clips left off, that hides nothing. If
    # not, it counts for as long as people see it: ONE picture of a made-up card can be shown for 10 seconds.
    left_off = page[page >= clip_starts[0]][-1:]
    if not left_off.size or bits_off(hashes[-1:], left_off, pages, slack)[0] > MATCH_THRESHOLD:
        held = int(upload.held * fps)
        page = np.pad(page, (0, held), constant_values=0 if likes_card[-1] else NOT_IN_REEL)
        screen = np.pad(screen, (0, held), constant_values=len(hashes) - 1)

    # Compare what is on screen at each step, then every frame of the file at the step it appears in.
    steps = np.arange(len(page))
    step_of = np.clip(np.floor(upload.times * fps + 0.1).astype(int), 0, len(page) - 1)  # (0.1: rounding)
    bits = bits_off(hashes[screen], page, pages, slack)
    np.maximum.at(bits, step_of, bits_off(hashes, page[step_of], pages, slack))
    in_reel = page != NOT_IN_REEL
    different = in_reel & (bits > MATCH_THRESHOLD)
    matching = bits[in_reel & ~different]
    nothing = steps / fps < upload.times[0] - upload.gap  # before the first picture appears
    if upload.blank is not None:
        nothing |= upload.blank[screen]
        np.logical_and.at(nothing, step_of, upload.blank)

    on_card = (page >= 0) & (page < clip_starts[0])
    frames_shown = [*enumerate(screen), *zip(step_of, range(len(hashes)), strict=True)]
    card_frames = [(step, frame) for step, frame in frames_shown if on_card[step] and likes_card[frame]]
    card, changed, unclear = read_cards(upload, signed, card_frames, len(page))
    typical = float(np.median(matching)) if len(matching) else 0.0
    return Comparison(page, different, nothing, card, changed, unclear, typical), clip_starts


def without_glitches(wrong: np.ndarray, fps: float) -> np.ndarray:
    """The wrong steps that are too many to be glitches. Steps under GLITCH_WINDOW apart count together."""
    steps = np.flatnonzero(wrong)
    kept = np.zeros(len(wrong), dtype=bool)
    for group in np.split(steps, np.flatnonzero(np.diff(steps) > GLITCH_WINDOW * fps) + 1):
        kept[group] = len(group) > GLITCH_SECONDS * fps + 1e-6
    return kept


# --- What it says about each part ---


def _seconds(step: float, fps: float) -> float:
    return round(float(step) / fps, 2)


def broken_at(steps: np.ndarray, pages: np.ndarray, allowed: float) -> list[int]:
    """The steps where a clip stops running straight: frames cut out of it, or something put in.

    In an unbroken clip the page and the step go up together, so page - step never changes. `allowed` is
    how far it may drift (a copy that shows a frame twice or drops one).
    """
    broken, ahead = [], pages - steps
    anchor = ahead[0]
    for k in range(1, len(steps)):
        if abs(ahead[k] - anchor) > allowed or steps[k] - steps[k - 1] - 1 > allowed:
            broken.append(int(steps[k - 1]) + 1)
            anchor = ahead[k]
    return broken


def clip_result(clip: Clip, first_page: int, seen: Comparison, wrong: np.ndarray, fps: float) -> dict:
    """One clip's row of the CheckResult. wrong: the steps that are too many to be glitches.

    "checked" and "passed" count the manifest's half-second points: the ones a person can look up.
    """
    row = {
        "index": clip.index, "status": "missing",
        "source_start": round(clip.source_start, 2), "source_end": round(clip.source_end, 2),
        "found_start": None, "found_end": None, "checked": len(clip.checkpoints), "passed": 0,
        "altered_at": [],
    }  # fmt: skip
    count, allowed = len(clip.hashes), GLITCH_SECONDS * fps
    inside = (seen.page >= first_page) & (seen.page < first_page + count)
    steps = np.flatnonzero(inside)
    if np.count_nonzero(inside & ~seen.different) <= allowed:
        return row
    pages = seen.page[steps] - first_page
    edits = broken_at(steps, pages, max(1, allowed)) + [start for start, _ in runs(wrong & inside)]
    # A re-encoder often drops a last frame or two, and a cut can land a few frames off.
    shorter = max(3, allowed)
    if edits:
        row["status"] = "altered"
        row["altered_at"] = sorted({_seconds(step, fps) for step in edits})[:MAX_LISTED]
    elif pages.min() > shorter or pages.max() < count - 1 - shorter:
        row["status"] = "trimmed"
    else:
        row["status"] = "match"
    row["found_start"], row["found_end"] = _seconds(steps[0], fps), _seconds(steps[-1] + 1, fps)
    shown = np.isin(clip.checkpoints, pages)
    failed = np.isin(clip.checkpoints, pages[seen.different[steps]])
    row["checked"], row["passed"] = int(shown.sum()), int((shown & ~failed).sum())
    return row


def title_result(seen: Comparison, fps: float) -> dict:
    """Is the title card the one ClipIt drew? "cut" means there is no title card in the video."""
    showing = runs(seen.card)
    if not showing:
        return {"status": "cut", "start": None, "end": None}
    # A frame or two may be off, but only next to frames that do match.
    matches = (seen.card & ~seen.changed_card & ~seen.unclear_card).any()
    allowed = GLITCH_SECONDS * fps if matches else 0
    status = MATCH
    if seen.unclear_card.sum() > allowed:
        status = UNCLEAR
    if seen.changed_card.sum() > allowed:
        status = CHANGED
    start, end = showing[0]
    return {"status": status, "start": _seconds(start, fps), "end": _seconds(end, fps)}


def time_ranges(flags: np.ndarray, fps: float) -> list[list[float]]:
    """[start, end] in seconds of each run of flagged steps, joining runs that almost touch."""
    joined: list[list[int]] = []
    for start, end in runs(flags):
        if joined and start - joined[-1][1] <= GLITCH_SECONDS * fps:
            joined[-1][1] = end
        else:
            joined.append([start, end])
    return [[_seconds(start, fps), _seconds(end, fps)] for start, end in joined[:MAX_LISTED]]


# --- The verdict ---


def decide(statuses: list[str], unexplained: list, title: str = "cut", typical_bits: float = 0) -> str:
    if all(status == "missing" for status in statuses):
        return "not_found"
    if title == CHANGED:
        return "altered"
    if "altered" in statuses or unexplained:
        return "unclear" if typical_bits >= WHOLE_PICTURE_BITS else "altered"
    return "partial" if "missing" in statuses or "trimmed" in statuses or title == UNCLEAR else "verified"


NOT_FOUND_SUMMARY = (
    "We couldn't find this reel's clips in this video. It may be a different video, or a copy whose picture "
    "was changed: cropped, rotated, filmed off a screen, or with a border or logo added."
)
UNCLEAR_SUMMARY = (
    "The whole picture of this video is different from the signed reel (cropped, filtered, or very low "
    "quality), so some of it can't be compared. That doesn't mean it was edited: ask for the original file."
)


def summarize(
    verdict: str, statuses: list[str], exact_copy: bool, signature_valid: bool | None, title: str, added: bool
) -> str:
    """One or two plain sentences for the top of the results."""
    if signature_valid is False:
        return "ClipIt's signature on this reel's record doesn't match, so these results can't be trusted."
    if verdict == "verified" and exact_copy:
        return "This is the exact reel ClipIt signed, and every clip matches the full game film."
    if verdict == "verified":
        return "Every clip in this video matches the full game film, frame by frame."
    if verdict == "partial":
        whole = sum(status == "match" for status in statuses)
        clips = f"{len(statuses)} clip" if len(statuses) == 1 else f"{len(statuses)} clips"
        look = "But we can't compare the title card, so check yourself that it names the right athlete."
        if whole == len(statuses):
            return f"Every clip matches the full game film. {look}"
        short = f"The clips in this video check out, but it has only {whole} of the {clips} in full."
        return f"{short} {look}" if title == UNCLEAR else short
    if verdict == "altered" and title == CHANGED:
        return "The title card isn't the one ClipIt made for this reel: something on it is different."
    if verdict == "altered" and added:
        return "Parts of this video aren't part of the signed reel: it was edited or has other footage in it."
    if verdict == "altered":
        return "A clip in this video was edited: part of it was cut out, moved or replaced."
    return UNCLEAR_SUMMARY if verdict == "unclear" else NOT_FOUND_SUMMARY


def upload_info(upload: Upload) -> dict:
    seconds = round(upload.duration + upload.held, 2)
    return {"duration": seconds, "width": upload.width, "height": upload.height}


def check_upload(upload: Upload, manifest: dict, *, signature_valid: bool | None = None) -> dict:
    """The CheckResult for an already decoded upload (see hash_upload) against one manifest."""
    signed = read_manifest(manifest)
    fps = signed.fps
    seen, clip_starts = compare(upload, signed)
    outside = (seen.page == NOT_IN_REEL) & ~seen.nothing
    wrong = without_glitches(outside | seen.different, fps)
    rows = []
    for clip, first_page in zip(signed.clips, clip_starts, strict=True):
        row = clip_result(clip, first_page, seen, wrong, fps)
        if row["status"] == "missing":  # then what was laid next to it isn't it: it's something else
            last_page = first_page + len(clip.hashes) - 1
            outside |= seen.different & (seen.page >= first_page) & (seen.page <= last_page)
        rows.append(row)
    outside |= seen.different & (seen.page < clip_starts[0])  # where the title card should be
    title = title_result(seen, fps)
    statuses = [row["status"] for row in rows]
    found = any(status != "missing" for status in statuses)
    unexplained = time_ranges(wrong & outside, fps) if found else []
    verdict = decide(statuses, unexplained, title["status"], seen.typical_bits)
    exact_copy = upload.sha256 == manifest["reel"].get("sha256")
    return {
        "verdict": verdict,
        "reel_id": manifest.get("reel_id"),
        "exact_copy": exact_copy,
        "signature_valid": signature_valid,
        "threshold": MATCH_THRESHOLD,
        "upload": upload_info(upload),
        "player": manifest.get("player"),
        "title_card": title,
        "clips": rows,
        "unexplained": unexplained,
        "summary": summarize(
            verdict, statuses, exact_copy, signature_valid, title["status"], bool(unexplained)
        ),
    }
