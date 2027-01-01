"""Laying a copy next to the signed reel: for every moment of the copy, what does it show?

reel_walk.py finds which page of the signed reel each step of the copy shows. Here we compare the pictures:
does it really look like that page, is it blank, and is the title card the right one? reel_judge.py then
decides what that says about each clip and the whole video.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fingerprint import MATCH_THRESHOLD
from .moments import another_moment, visible_squares
from .reel_walk import NOT_IN_REEL, best_walk, on_screen
from .signed_reel import SignedReel
from .title_card import CHANGED, UNCLEAR, compare_cards
from .upload_frames import Upload

# Measured: honest copies (re-encoded, shrunk, other frame rates, untagged colors) have at most 0.13 s of
# wrong steps in a row or close together. The shortest fake insert we could make mean anything was 0.27 s.
GLITCH_SECONDS = 0.15


@dataclass
class Comparison:
    """The copy next to the signed reel. One value per step in every array."""

    page: np.ndarray  # which page of the signed reel is shown (or NOT_IN_REEL)
    different: np.ndarray  # shows a page, but looks different from it or is another moment (moments.py)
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


def without_stray_pages(page: np.ndarray, clip_starts: list[int], allowed: float) -> np.ndarray:
    """The walk may lay a clip a page early or late (reel_walk.step_points). In a copy with the clips in
    another order, that page is the last one of the clip before it in the signed reel, or the first one of the
    clip after. Up to `allowed` such stray pages aren't a piece of that other clip: show the edge of this clip
    a bit longer instead.

    Only if the other clip is really shown somewhere. If not, somebody cut this clip out of the reel a bit
    loosely. Then those pages are fine as they are, and moving them would look like a cut."""
    page = page.copy()
    clip_of = np.searchsorted(clip_starts, page, side="right")  # 1: the first clip. 0: none
    shown = np.bincount(clip_of, minlength=len(clip_starts) + 1)  # how many steps show each clip
    for steps in np.split(np.arange(len(page)), np.flatnonzero(np.diff(page) != 1) + 1):
        first, last = clip_of[steps[0]], clip_of[steps[-1]]
        early, late = steps[clip_of[steps] == first], steps[clip_of[steps] == last]
        if first < last and 0 < first and len(early) <= allowed < shown[first]:
            page[early] = clip_starts[first]  # where the next clip starts
        if first < last and len(late) <= allowed < shown[last]:
            page[late] = clip_starts[last - 1] - 1  # where the clip before ends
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


def moments_wrong(
    upload: Upload, signed: SignedReel, clip_starts: list[int], frame: np.ndarray, page: np.ndarray
) -> np.ndarray:
    """For each (frame of the copy, page it should be): is it another moment of that clip? (moments.py)"""
    wrong = np.zeros(len(page), dtype=bool)
    for clip, first in zip(signed.clips, clip_starts, strict=True):
        if clip.pictures is None or upload.tiny is None:  # a reel signed before there were tiny pictures
            continue
        shown = np.flatnonzero((page >= first) & (page < first + len(clip.hashes)))
        seen = visible_squares(upload.tiny[frame[shown]], signed.mask)
        film = visible_squares(clip.pictures, signed.mask)
        wrong[shown] = another_moment(seen, page[shown] - first, film, signed.apart, signed.fps, upload.gap)
    return wrong


def walk(
    upload: Upload, signed: SignedReel, clip_starts: list[int], pages: np.ndarray, screen: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(the page of the signed reel, the frame of the copy on screen) at each step."""
    hashes, fps = upload.hashes_for(signed.mask), signed.fps
    page, _ = best_walk(hashes[screen], pages, fps)
    slack = slack_of(upload, fps)
    bits = bits_off(hashes[screen], page, pages, slack)
    page = without_repeats(page, bits, clip_starts[0], allowed=GLITCH_SECONDS * fps)
    page = without_stray_pages(page, clip_starts, allowed=max(1, GLITCH_SECONDS * fps))
    likes_card = looks_like_the_card(hashes, signed)
    if clip_starts[0] > 0:
        page[(page == NOT_IN_REEL) & likes_card[screen]] = 0  # a still picture may be shown a bit longer

    # The last picture may stay on screen for long. If it's where the clips left off, that hides nothing. If
    # not, it counts for as long as people see it: ONE picture of a made-up card can be shown for 10 seconds.
    left_off, last = page[page >= clip_starts[0]][-1:], len(hashes) - 1
    hides = not left_off.size or bits_off(hashes[-1:], left_off, pages, slack)[0] > MATCH_THRESHOLD
    if not hides:  # the same place. The same moment, too?
        shown = np.append(screen, last), np.append(page, left_off)
        hides = moments_wrong(upload, signed, clip_starts, *shown)[-1]
    if hides:
        held = int(upload.held * fps)
        page = np.pad(page, (0, held), constant_values=0 if likes_card[-1] else NOT_IN_REEL)
        screen = np.pad(screen, (0, held), constant_values=last)
    return page, screen


def slack_of(upload: Upload, fps: float) -> int:
    """A slow copy shows a frame early or late: this many pages."""
    return max(1, int(np.ceil(upload.gap * fps / 2 - 1e-6)))


def looks_like_the_card(hashes: np.ndarray, signed: SignedReel) -> np.ndarray:
    """For each frame of the copy: does it look like the title card?"""
    if signed.title_phash is None:
        return np.zeros(len(hashes), dtype=bool)
    return np.bitwise_count(hashes ^ np.uint64(signed.title_phash)) <= MATCH_THRESHOLD


def look(
    upload: Upload, signed: SignedReel, clip_starts: list[int], pages: np.ndarray, page: np.ndarray,
    screen: np.ndarray,
) -> Comparison:  # fmt: skip
    """Compare what is on screen at each step, then every frame of the file at the step it appears in."""
    hashes, fps, slack = upload.hashes_for(signed.mask), signed.fps, slack_of(upload, signed.fps)
    steps = np.arange(len(page))
    step_of = np.clip(np.floor(upload.times * fps + 0.1).astype(int), 0, len(page) - 1)  # (0.1: rounding)
    bits = bits_off(hashes[screen], page, pages, slack)
    np.maximum.at(bits, step_of, bits_off(hashes, page[step_of], pages, slack))
    different = (page != NOT_IN_REEL) & (bits > MATCH_THRESHOLD)
    matching = bits[(page >= clip_starts[0]) & ~different]  # (only clips: a title card is easy to match)

    # The pictures that do look the same: are they the right moment, too?
    at, frame = np.concatenate([steps, step_of]), np.concatenate([screen, np.arange(len(hashes))])
    alike = np.flatnonzero(~different[at])
    wrong = moments_wrong(upload, signed, clip_starts, frame[alike], page[at[alike]])
    different[at[alike[wrong]]] = True

    nothing = steps / fps < upload.times[0] - upload.gap  # before the first picture appears
    last = np.flatnonzero(screen == len(hashes) - 1)
    if last.size and page[last[0]] != NOT_IN_REEL and not different[last[0]]:
        nothing[last] = True  # a slow copy's last picture stays a bit past the end: that's the same picture
    if upload.blank is not None:
        nothing |= upload.blank[screen]
        np.logical_and.at(nothing, step_of, upload.blank)
    on_card, likes_card = (page >= 0) & (page < clip_starts[0]), looks_like_the_card(hashes, signed)
    frames_shown = zip(at, frame, strict=True)
    card_frames = [(step, number) for step, number in frames_shown if on_card[step] and likes_card[number]]
    card, changed, unclear = read_cards(upload, signed, card_frames, len(page))
    typical = float(np.median(matching)) if len(matching) else 0.0
    return Comparison(page, different, nothing, card, changed, unclear, typical)


def compare(upload: Upload, signed: SignedReel) -> tuple[Comparison, list[int]]:
    """Walk through the copy and compare every frame. Also returns the page each clip starts on."""
    pages, clip_starts = pages_of(signed)
    screen = on_screen(upload.times, upload.duration, upload.gap, signed.fps)
    page, shown = walk(upload, signed, clip_starts, pages, screen)
    return look(upload, signed, clip_starts, pages, page, shown), clip_starts
