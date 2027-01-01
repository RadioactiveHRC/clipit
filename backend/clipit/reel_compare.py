"""Laying a copy next to the signed reel: for every moment of the copy, what does it show?

reel_walk.py finds which page of the signed reel each step of the copy shows. Here we compare the pictures:
does it really look like that page, is it blank, and is the title card the right one? reel_judge.py then
decides what that says about each clip and the whole video.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fingerprint import MATCH_THRESHOLD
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
