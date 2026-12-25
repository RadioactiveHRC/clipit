"""Check a copy of a reel against its signed manifest, frame by frame ("Check a reel").

A recruiter uploads the reel they were sent. It may be re-encoded, shrunk, trimmed, or just one clip.
How we decide whether it is honest:

1. Exact copy? If its SHA-256 equals the signed reel's, it is byte-for-byte the file ClipIt made.
   (We still check the frames: it's fast, and it shows where every clip is.)
2. Decode the upload once and phash every frame (at most 30 a second), with the badge corner painted
   gray exactly like the manifest's hashes were made (upload_frames.py).
3. Find each clip ON ITS OWN, comparing EVERY one of its frames (clip_align.py). It may start later
   in the file (title card cut off), be cut short by the file's start or end, or have an edit inside.
   We never search the whole file for "some frame that looks similar": a fixed camera makes far-apart
   moments look alike. A frame only passes if it looks like the moment the signed manifest CLAIMS.
4. A clip "matches" if (almost) every frame passes. It is "trimmed" if what the file has of it
   matches but the file's start or end cuts part of it off, "missing" if it clearly isn't there, and
   else "altered": we list where the failing stretches and edits are.
5. The title card just before the first clip found must be the card ClipIt drew for THIS athlete
   (title_card.py). Other parts of the file that no found clip explains are "unexplained": footage
   that isn't part of the signed reel.
6. The verdict: verified (everything matches), partial (everything in the file checks out, but some
   clips are missing or cut short), altered (something changed or was added), not_found (no clip).
Only the pictures are compared. The sound is not checked.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .clip_align import Found, find_clip, on_grid, piece_spans, runs, shift_scores
from .fingerprint import MATCH_THRESHOLD
from .hashing import sha256_file
from .signed_reel import BadManifest, Clip, SignedReel, read_manifest
from .title_card import same_card
from .upload_frames import UnreadableVideo, Upload, VideoTooLong, hash_upload

__all__ = ["BadManifest", "UnreadableVideo", "VideoTooLong", "check_file", "check_video", "match_manifest"]

MAX_LISTED = 20  # at most this many altered times per clip
MIN_FOUND_SECONDS = 0.5  # a clip needs at least this much matching footage in the file to be "found"
MAX_MEDIAN_BITS = 4  # ...and half its frames within 4 bits: honest copies are 0-2, the same fixed
# camera a second or two away is 5-6 (it may pass every frame by a whisker, but it isn't the clip)
ALLOWED_FAILS = 0.05  # a matching clip may have a few frames re-encoding blurred past the threshold...
MAX_FAIL_RUN = 2  # ...but never more than 2 in a row (a swapped-in moment is many frames long)
QUICK_EVERY = 15  # without a reel id, reels are first ranked on every 15th frame (half a second)
FULLY_CHECKED = 3  # ...and the best 3 are then checked frame by frame


def min_unexplained(gap: float) -> float:
    """Shorter stretches are rounding (a frame or two where pieces meet), not tampering."""
    return max(0.15, 3 * gap)


# --- Steps 4 to 6 ---


def _seconds(step: float, fps: float) -> float:
    return round(float(step) / fps, 2)


def clip_result(
    clip: Clip, found: Found, steps: int, fps: float, shortest: float, sliver: bool = False
) -> tuple[dict, list[tuple[int, int]]]:
    """One clip's row of the CheckResult, and the stretches of the file (in steps) it explains.

    Every frame decides the status. "checked" and "passed" count the manifest's half-second points,
    the checkpoints a person can look up in the manifest. Up to `shortest` seconds at either end of a
    clip are rounding (a re-encoder drops a last frame, a cut lands a frame early). sliver=True: under
    MIN_FOUND_SECONDS of the clip may count, if every frame of it matches (see check_upload).
    """
    distance, pieces = found.distance.copy(), []
    for piece in found.pieces:  # each piece must look like the clip on its own (see MAX_MEDIAN_BITS)
        seen = distance[piece.start : piece.end]
        if (seen >= 0).any() and np.median(seen[seen >= 0]) <= MAX_MEDIAN_BITS:
            pieces.append(piece)
        else:
            distance[piece.start : piece.end] = -1
    compared = distance >= 0
    passed = compared & (distance <= MATCH_THRESHOLD)
    points = clip.checkpoints
    row = {
        "index": clip.index, "status": "missing",
        "source_start": round(clip.source_start, 2), "source_end": round(clip.source_end, 2),
        "found_start": None, "found_end": None, "checked": len(points), "passed": 0, "altered_at": [],
    }  # fmt: skip
    clean = sliver and passed.any() and not (compared & ~passed).any()
    enough = clean or int(passed.sum()) >= max(1, round(MIN_FOUND_SECONDS * fps))
    if not pieces or not enough:
        return row, []
    count = len(clip.hashes)
    frames = np.arange(count)
    step_of = np.full(count, -1)  # where each clip frame is in the file (in steps)
    in_piece = np.zeros(count, dtype=bool)
    for piece in pieces:
        step_of[piece.start : piece.end] = frames[piece.start : piece.end] + piece.shift
        in_piece[piece.start : piece.end] = True
    # A frame in no piece would be at its nearest piece's shift: off the file = trimmed, else cut out.
    before, after = frames < pieces[0].start, frames >= pieces[-1].end
    would_be = frames + np.where(before, pieces[0].shift, pieces[-1].shift)
    outside = (in_piece & ~compared) | ((before | after) & ((would_be < 0) | (would_be >= steps)))
    cut = ~in_piece & ~outside
    # Whatever the first and last few frames are (up to `shortest` seconds), they don't count.
    lead, trail = int(np.argmax(passed)), int(np.argmax(passed[::-1]))
    judged = np.ones(count, dtype=bool)
    judged[: lead if lead <= shortest * fps + 1e-6 else 0] = False
    judged[count - (trail if trail <= shortest * fps + 1e-6 else 0) :] = False
    failing = runs(compared & ~passed & judged)
    edits = []  # file steps where the clip is broken: pieces meeting, or frames cut out at an end
    if len(pieces) > 1:
        edits.append(pieces[0].end + pieces[0].shift)
    if (cut & before & judged).any():
        edits.append(pieces[0].start + pieces[0].shift)
    if (cut & after & judged).any():
        edits.append(pieces[-1].end + pieces[-1].shift)
    blurred = sum(length for _, length in failing) <= ALLOWED_FAILS * compared.sum()
    if edits or not blurred or any(length > MAX_FAIL_RUN for _, length in failing):
        row["status"] = "altered"
        at = {_seconds(step_of[start], fps) for start, _ in failing} | {_seconds(step, fps) for step in edits}
        row["altered_at"] = sorted(at)[:MAX_LISTED]
    else:
        row["status"] = "trimmed" if (outside & judged).any() else "match"
    spans = piece_spans(pieces, steps)
    row["found_start"] = _seconds(min(start for start, _ in spans), fps)
    row["found_end"] = _seconds(max(end for _, end in spans), fps)
    row["checked"] = int((compared & judged)[points].sum())
    row["passed"] = int((passed & judged)[points].sum())
    return row, spans


def title_result(
    upload: Upload, signed: SignedReel, at_step: np.ndarray, first: int
) -> tuple[dict, list[tuple[int, int]]]:
    """Is the title card before the first clip found (file step `first`) the one ClipIt drew?

    Each step before it is the signed card, another card that looks like it but says something else
    (a changed name or number), or other footage (left unexplained). Returns
    ({"status": "match" | "changed" | "cut", "start", "end"}, the steps it explains), where "cut"
    means the file has no title card.
    """
    if signed.title_phash is None or signed.title_picture is None or first <= 0:
        return {"status": "cut", "start": None, "end": None}, []
    hashes = upload.hashes_for(signed.mask)
    card = np.zeros(first, dtype=bool)
    other = np.zeros(first, dtype=bool)
    for step in range(first):
        frame = int(at_step[step])
        seen = upload.pictures.get(frame)  # kept only for frames that look like a title card
        if seen is not None and (int(hashes[frame]) ^ signed.title_phash).bit_count() <= MATCH_THRESHOLD:
            same = same_card(seen, signed.title_picture)
            card[step], other[step] = same, not same
    # A frame or two of another card is a blend where the card meets a clip, not a changed card.
    changed = other.sum() / signed.fps >= min_unexplained(upload.gap) - 1e-6
    shown = card | other if changed else card
    if not shown.any():
        return {"status": "cut", "start": None, "end": None}, []
    steps = np.flatnonzero(shown)
    title = {
        "status": "changed" if changed else "match",
        "start": _seconds(steps[0], signed.fps),
        "end": _seconds(steps[-1] + 1, signed.fps),
    }
    return title, [(start, start + length) for start, length in runs(shown)]


def unexplained_ranges(
    duration: float, explained: list[tuple[float, float]], shortest: float
) -> list[list[float]]:
    """Stretches of the file (at least `shortest` seconds) that nothing explains."""
    gaps, at = [], 0.0
    for start, end in sorted(explained):
        if start - at >= shortest - 1e-6:
            gaps.append([round(at, 2), round(start, 2)])
        at = max(at, end)
    if duration - at >= shortest - 1e-6:
        gaps.append([round(at, 2), round(duration, 2)])
    return gaps


def decide(statuses: list[str], unexplained: list, title: str = "cut") -> str:
    if all(status == "missing" for status in statuses):
        return "not_found"
    if "altered" in statuses or unexplained or title == "changed":
        return "altered"
    return "partial" if "missing" in statuses or "trimmed" in statuses else "verified"


def summarize(
    verdict: str, statuses: list[str], exact_copy: bool, signature_valid: bool | None, title: str, added: bool
) -> str:
    """One plain sentence for the top of the results."""
    if signature_valid is False:
        return "ClipIt's signature on this reel's record doesn't match, so these results can't be trusted."
    if verdict == "verified" and exact_copy:
        return "This is the exact reel ClipIt signed, and every clip matches the full game film."
    if verdict == "verified":
        return "Every clip in this video matches the full game film, frame by frame."
    if verdict == "partial":
        whole = sum(status == "match" for status in statuses)
        clips = f"{len(statuses)} clip" if len(statuses) == 1 else f"{len(statuses)} clips"
        return f"Everything in this video checks out, but it has only {whole} of the {clips} in full."
    if verdict == "altered" and title == "changed":
        return "The title card isn't the one ClipIt made for this athlete: the name or details were changed."
    if verdict == "altered" and added:
        return "Parts of this video aren't part of the signed reel: it was edited or has other footage in it."
    if verdict == "altered":
        return "A clip in this video was edited: part of it was cut out, moved or replaced."
    return "None of this reel's clips are in this video."


def check_upload(upload: Upload, manifest: dict, *, signature_valid: bool | None = None) -> dict:
    """The CheckResult for an already hashed upload (see hash_upload) against one manifest."""
    signed = read_manifest(manifest)
    grid, at_step = on_grid(upload.times, upload.hashes_for(signed.mask), upload.duration, signed.fps)
    steps, fps, shortest = len(grid), signed.fps, min_unexplained(upload.gap)
    rows, spans, founds, previous = [], [], [], 0
    for clip in signed.clips:
        found = find_clip(grid, clip.hashes, clip.first, previous, fps)
        row, clip_spans = clip_result(clip, found, steps, fps, shortest)
        if clip_spans:
            previous = found.pieces[0].shift - clip.first
            spans += clip_spans
        rows.append(row)
        founds.append(found)
    # An excerpt cut a moment into the clip next to it starts (or ends) with a sliver of that clip:
    # too short to be found on its own, but real. It counts if it is at the file's very start or end,
    # right against a clip that was found, and every frame of it matches.
    for index, (clip, found) in enumerate(zip(signed.clips, founds, strict=True)):
        sliver = piece_spans(found.pieces, steps) if rows[index]["status"] == "missing" else []
        if (
            sliver
            and (sliver[0][0] == 0 or sliver[-1][1] == steps)
            and any(
                abs(start - sliver[-1][1]) <= shortest * fps or abs(sliver[0][0] - end) <= shortest * fps
                for start, end in spans
            )
        ):
            rows[index], clip_spans = clip_result(clip, found, steps, fps, shortest, sliver=True)
            spans += clip_spans
    first = min((start for start, _ in spans), default=0)
    title, card_spans = title_result(upload, signed, at_step, first)
    explained = [(start / fps, end / fps) for start, end in spans + card_spans]
    unexplained = unexplained_ranges(upload.duration, explained, shortest) if spans else []
    statuses = [row["status"] for row in rows]
    verdict = decide(statuses, unexplained, title["status"])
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


def upload_info(upload: Upload) -> dict:
    return {"duration": round(upload.duration, 2), "width": upload.width, "height": upload.height}


def no_match_result(upload: Upload) -> dict:
    """The CheckResult when the file isn't any reel ClipIt has signed."""
    return {
        "verdict": "not_found", "reel_id": None, "exact_copy": False, "signature_valid": None,
        "threshold": MATCH_THRESHOLD, "upload": upload_info(upload), "player": None, "title_card": None,
        "clips": [], "unexplained": [],
        "summary": "This video doesn't match any reel ClipIt has signed.",
    }  # fmt: skip


# --- Which signed reel is it? (no reel id given) ---


def _quick_score(upload: Upload, signed: SignedReel) -> int:
    """A fast first guess at how much of this reel is in the file: every 15th frame, best shift each."""
    grid, _ = on_grid(upload.times, upload.hashes_for(signed.mask), upload.duration, signed.fps)
    return sum(
        max(0, int(shift_scores(grid, clip.hashes, len(clip.hashes), every=QUICK_EVERY).max()))
        for clip in signed.clips
    )


def _rank(result: dict) -> tuple[int, float, int, int]:
    """Better match first: more whole clips, less unexplained footage, fewer missing clips, more
    passing checkpoints."""
    statuses = [clip["status"] for clip in result["clips"]]
    extra = sum(end - start for start, end in result["unexplained"])
    if result["title_card"] and result["title_card"]["status"] == "changed":
        extra += result["title_card"]["end"] - result["title_card"]["start"]
    passed = sum(clip["passed"] for clip in result["clips"] if clip["status"] != "missing")
    return statuses.count("match"), -round(extra, 2), -statuses.count("missing"), passed


def best_match(upload: Upload, manifests: list[dict]) -> dict | None:
    """Which of these signed reels the upload is a copy of, or None if it isn't any of them.

    Reels can share plays (two athletes in the same game), so a quick ranking picks the likely few,
    and those are checked in full: the most whole clips with the least unexplained footage wins.
    """
    for manifest in manifests:  # byte for byte the same file: no need to compare frames
        if upload.sha256 == manifest.get("reel", {}).get("sha256"):
            return manifest
    likely = []
    for manifest in manifests:
        try:
            score = _quick_score(upload, read_manifest(manifest))
        except BadManifest:
            continue
        if score > 0:
            likely.append((score, manifest))
    likely.sort(key=lambda pair: -pair[0])
    best, best_rank = None, None
    for _, manifest in likely[:FULLY_CHECKED]:
        result = check_upload(upload, manifest)
        if result["verdict"] != "not_found" and (best_rank is None or _rank(result) > best_rank):
            best, best_rank = manifest, _rank(result)
    return best


# --- Whole files ---


def read_upload(path: Path | str, manifests: list[dict], sha256: str | None = None, crop=None) -> Upload:
    """Decode a file once, with every badge corner and title card these signed reels need."""
    masks, titles = [], []
    for manifest in manifests:
        try:
            signed = read_manifest(manifest)
        except BadManifest:
            continue
        masks.append(signed.mask)
        if signed.title_phash is not None:
            titles.append((signed.mask, signed.title_phash))
    return hash_upload(path, masks, sha256=sha256, titles=titles, crop=crop)


def _check_once(
    upload: Upload, candidates: list[tuple[dict, bool | None]], chosen: bool
) -> tuple[dict | None, dict]:
    if chosen:
        manifest, valid = candidates[0]
        return manifest, check_upload(upload, manifest, signature_valid=valid)
    best = best_match(upload, [manifest for manifest, _ in candidates])
    if best is None:
        return None, no_match_result(upload)
    valid = next(valid for manifest, valid in candidates if manifest is best)
    return best, check_upload(upload, best, signature_valid=valid)


def check_file(path: Path | str, candidates: list[tuple[dict, bool | None]], *, sha256: str | None = None,
               chosen: bool = False) -> tuple[dict | None, dict]:  # fmt: skip
    """(the matched manifest, its CheckResult) for a file. candidates: (manifest, signature valid?).

    chosen=True: check against the first candidate (the reel the recruiter named). Else find which
    candidate the file is a copy of. If nothing matched and the picture has black bars around it (a
    copy squeezed into a square or tall video), we cut the bars off and look once more.
    """
    manifests = [manifest for manifest, _ in candidates]
    upload = read_upload(path, manifests, sha256=sha256)
    matched, result = _check_once(upload, candidates, chosen)
    if result["verdict"] == "not_found" and any(upload.bars):
        without_bars = read_upload(path, manifests, sha256=upload.sha256, crop=upload.bars)
        second = _check_once(without_bars, candidates, chosen)
        if second[1]["verdict"] != "not_found":
            matched, result = second
    return matched, result


def check_video(upload_path: Path | str, manifest: dict, *, signature_valid: bool | None = None) -> dict:
    """Check one file against one signed manifest. Returns a CheckResult (see the module docstring)."""
    read_manifest(manifest)  # a damaged manifest: BadManifest before the slow part
    return check_file(upload_path, [(manifest, signature_valid)], chosen=True)[1]


def match_manifest(upload_path: Path | str, manifests: list[dict]) -> dict | None:
    """Which signed reel (manifest) a file is a copy of, or None if it isn't any of them."""
    if not manifests:
        return None
    sha256 = sha256_file(upload_path)
    for manifest in manifests:
        if sha256 == manifest.get("reel", {}).get("sha256"):
            return manifest
    return check_file(upload_path, [(manifest, None) for manifest in manifests], sha256=sha256)[0]
