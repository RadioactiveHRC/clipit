"""What a walk through a copy (reel_walk.py) says about it: is every clip there, whole and unchanged?

The clock here ticks once per frame of the signed reel; one tick is a "step". For every step we know
which page of the signed reel the copy shows, or that it shows something else. A step is "wrong" if
- its picture isn't in the signed reel at all, or
- the picture is more than MATCH_THRESHOLD bits away from the page it should be, or
- it shows the same place, but at another moment: the players are somewhere else (moments.py).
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

import numpy as np

from .fingerprint import MATCH_THRESHOLD
from .reel_compare import GLITCH_SECONDS, Comparison, compare
from .reel_walk import NOT_IN_REEL, runs
from .signed_reel import Clip, read_manifest
from .title_card import CHANGED, MATCH, UNCLEAR
from .upload_frames import Upload

GLITCH_WINDOW = 2.0  # seconds (GLITCH_SECONDS is in reel_compare.py)
MAX_LISTED = 20  # at most this many times per list
# When even the frames that match are usually this far off, the whole picture was changed: cropped, filtered,
# or squeezed to terrible quality. (Honest copies: 0 to 2. Cropped by 2%, sepia, 320x180 at crf 48: 4 to 6.)
WHOLE_PICTURE_BITS = 4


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
