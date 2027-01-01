"""Check a copy of a reel ("Check a reel"): from an uploaded file to an answer.

A recruiter uploads the reel they were sent. It may be re-encoded, shrunk, trimmed, or just one clip.

1. Decode the file once and phash every frame, with the badge corner painted gray exactly like the
   manifest's hashes were made (upload_frames.py).
2. If we weren't told which reel it is, find it: a quick look at every signed reel, then a full check
   of the likely ones (best_match). Two athletes in one game can share a play, so if more than one
   athlete's reel fits equally well we say so, and never guess a name.
3. Walk through the copy and the signed reel side by side (reel_walk.py) and judge what we saw
   (reel_judge.py): every clip matches, or is trimmed, altered or missing.
4. Nothing found, and the picture has black bars around it? Cut the bars off and look once more.

If the file's SHA-256 equals the game film's, somebody uploaded the whole game instead of the reel. We say so,
because to the frame check everything around the clips would look like added footage.
If the file's SHA-256 equals the signed reel's, it is byte-for-byte the file ClipIt made. We still check
the frames: it's fast, and it shows where every clip is.
"""

from __future__ import annotations

from pathlib import Path

from .fingerprint import MATCH_THRESHOLD
from .hashing import sha256_file
from .reel_compare import pages_of
from .reel_judge import check_upload, upload_info
from .reel_walk import on_screen, quick_look
from .signed_reel import BadManifest, SignedReel, read_manifest
from .upload_frames import Bars, SeveralVideos, UnreadableVideo, Upload, VideoTooLong, hash_upload

__all__ = [
    "BadManifest", "SeveralVideos", "UnreadableVideo", "VideoTooLong", "WholeGameFilm",
    "check_file", "check_video", "match_manifest",
]  # fmt: skip

# Without a reel id, this many reels are checked in full after the quick look. One game can have many
# reels with the same plays (every remake is a new reel), and the quick look can't tell those apart.
FULLY_CHECKED = 50

Candidate = tuple[dict, bool | None]  # (a signed manifest, is its signature valid?)

SEVERAL_SUMMARY = (
    "This video fits more than one signed reel (athletes in the same game can share a play), so we can't "
    "say whose reel it is. Paste the reel's link to check it against that reel."
)
NO_REEL_SUMMARY = (
    "This video doesn't match any reel ClipIt has signed. If its picture was changed (cropped, rotated, "
    "filmed off a screen, or with a border or logo added), ask for the original file."
)


class WholeGameFilm(Exception):
    """The upload is the untouched game film a reel was cut from, not a copy of the reel."""


def no_match_result(upload: Upload, several: bool = False) -> dict:
    """The CheckResult when the file isn't any signed reel, or could be any one of several."""
    return {
        "verdict": "unclear" if several else "not_found", "reel_id": None, "exact_copy": False,
        "signature_valid": None, "threshold": MATCH_THRESHOLD, "upload": upload_info(upload),
        "player": None, "title_card": None, "clips": [], "unexplained": [],
        "summary": SEVERAL_SUMMARY if several else NO_REEL_SUMMARY,
    }  # fmt: skip


# --- Which signed reel is it? (no reel id given) ---


def _fit(result: dict) -> tuple:
    """How well a reel explains the video. Bigger is better: a valid signature, everything matches, more
    whole clips, less footage that isn't in the reel, and its own title card."""
    statuses = [clip["status"] for clip in result["clips"]]
    extra = sum(end - start for start, end in result["unexplained"])
    card = {"match": 3, "unclear": 2, "cut": 1, "changed": 0}[result["title_card"]["status"]]
    signed, verified = result["signature_valid"] is not False, result["verdict"] == "verified"
    return signed, verified, statuses.count("match"), -round(extra, 1), card


def _missing(result: dict) -> int:
    return sum(clip["status"] == "missing" for clip in result["clips"])


def _quick_score(upload: Upload, signed: SignedReel) -> int:
    pages, _ = pages_of(signed)
    screen = on_screen(upload.times, upload.duration, upload.gap, signed.fps)
    return quick_look(upload.hashes_for(signed.mask)[screen], pages, signed.fps)


def best_match(upload: Upload, candidates: list[Candidate]) -> tuple[dict | None, dict]:
    """(the signed reel this video is a copy of, its CheckResult), or (None, a result that says why)."""
    trusted_first = sorted(candidates, key=lambda candidate: candidate[1] is False)
    for manifest, valid in trusted_first:  # byte for byte the same file: no need to search
        if upload.sha256 == manifest["reel"].get("sha256"):
            return manifest, check_upload(upload, manifest, signature_valid=valid)
    likely = []
    for manifest, valid in trusted_first:
        score = _quick_score(upload, read_manifest(manifest))
        if score > 0:
            likely.append((score, manifest, valid))
    likely.sort(key=lambda row: -row[0])  # (equal scores keep their order: the newest reel first)
    checked = [
        (manifest, check_upload(upload, manifest, signature_valid=valid))
        for _, manifest, valid in likely[:FULLY_CHECKED]
    ]
    checked = [(manifest, result) for manifest, result in checked if result["verdict"] != "not_found"]
    if not checked:
        return None, no_match_result(upload)
    best = max(_fit(result) for _, result in checked)
    fitting = [(manifest, result) for manifest, result in checked if _fit(result) == best]
    if any(manifest.get("player") != fitting[0][0].get("player") for manifest, _ in fitting):
        return None, no_match_result(upload, several=True)
    return min(fitting, key=lambda pair: _missing(pair[1]))  # one athlete: the reel with the least left out


# --- Whole files ---


def readable(candidates: list[Candidate]) -> list[Candidate]:
    """Without the damaged manifests, so one bad file can't break the search for everybody else."""
    good = []
    for manifest, valid in candidates:
        try:
            read_manifest(manifest)
        except BadManifest:
            continue
        good.append((manifest, valid))
    return good


def _is_the_game_film(sha256: str | None, manifests: list[dict]) -> bool:
    sources = [manifest.get("source") for manifest in manifests]
    films = [source.get("sha256") for source in sources if isinstance(source, dict)]  # (else: damaged)
    return sha256 is not None and sha256 in films


def read_upload(
    path: Path | str, manifests: list[dict], sha256: str | None = None, crop: Bars | None = None
) -> Upload:
    """Decode a file once, with every badge corner and title card these signed reels need."""
    reels = [read_manifest(manifest) for manifest in manifests]
    titles = [(signed.mask, signed.title_phash) for signed in reels if signed.title_phash is not None]
    return hash_upload(path, [signed.mask for signed in reels], sha256=sha256, titles=titles, crop=crop)


def check_file(
    path: Path | str, candidates: list[Candidate], *, sha256: str | None = None, chosen: bool = False
) -> tuple[dict | None, dict]:
    """(the matched manifest, its CheckResult) for a file.

    chosen=True: check against the first candidate (the reel the recruiter named). Raises BadManifest if
    that one is damaged. Otherwise find which candidate the file is a copy of.
    Raises WholeGameFilm if it's the film itself.
    """
    if chosen:
        read_manifest(candidates[0][0])  # a damaged manifest: say so before the slow part
    else:
        candidates = readable(candidates)
    manifests = [manifest for manifest, _ in candidates]
    if _is_the_game_film(sha256, manifests):
        raise WholeGameFilm

    def look(upload: Upload) -> tuple[dict | None, dict]:
        if chosen:
            manifest, valid = candidates[0]
            return manifest, check_upload(upload, manifest, signature_valid=valid)
        return best_match(upload, candidates)

    upload = read_upload(path, manifests, sha256=sha256)
    answer = look(upload)
    if answer[1]["verdict"] == "not_found" and any(upload.bars):
        without_bars = look(read_upload(path, manifests, sha256=upload.sha256, crop=upload.bars))
        if without_bars[1]["verdict"] != "not_found":
            return without_bars
    return answer


def check_video(upload_path: Path | str, manifest: dict, *, signature_valid: bool | None = None) -> dict:
    """Check one file against one signed manifest. Returns a CheckResult (see reel_judge.py)."""
    return check_file(upload_path, [(manifest, signature_valid)], chosen=True)[1]


def match_manifest(upload_path: Path | str, manifests: list[dict]) -> dict | None:
    """Which signed reel (manifest) a file is a copy of, or None if it isn't any of them."""
    if not manifests:
        return None
    candidates: list[Candidate] = [(manifest, None) for manifest in manifests]
    return check_file(upload_path, candidates, sha256=sha256_file(upload_path))[0]
