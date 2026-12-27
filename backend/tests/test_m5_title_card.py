"""Is the title card in a copy the one ClipIt drew? (title_card.py, card_fit.py)

The two ways to be wrong are tested together: calling an honest copy's card changed accuses a real athlete,
and missing another athlete's name helps somebody who swapped it.
"""

from __future__ import annotations

import base64
from fractions import Fraction

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from clipit import fingerprint as fp
from clipit import overlays, reel_render, title_card
from tests import m5_spec_helpers as m5

PLAYER = {"name": "José Martínez", "number": "10", "position": "Midfielder", "grad_year": 2028}


@pytest.fixture(scope="module")
def game(tmp_path_factory):
    """Reel A of the Milestone 5 spec game (title card, then 2 clips), with its signed manifest."""
    return m5.signed_game(tmp_path_factory)


# --- Real copies ---


def test_a_title_card_picture_round_trips_as_text():
    small = np.random.default_rng(1).integers(0, 256, size=(64, 64)).astype(np.uint8)
    assert np.array_equal(title_card.picture_from_text(title_card.picture_text(small)), small)


@pytest.mark.parametrize("bad", ["", "not base64!", base64.b64encode(b"short").decode(), 12, None])
def test_a_title_card_picture_must_be_64_by_64_base64(bad):
    with pytest.raises(ValueError):
        title_card.picture_from_text(bad)


def test_the_signed_title_card_is_the_reels_own_card(game):
    reel = game.verify["a"]["manifest"]["reel"]
    signed = title_card.picture_from_text(reel["title_card"]["picture"])
    frames = m5.read_frames(game.paths["a"])
    title = round(reel["title_card_seconds"] * m5.FPS)
    for frame in frames[:title]:
        seen = title_card.seen_picture(frame)
        assert title_card.compare_cards(seen, signed) == title_card.MATCH
        washed_out = (seen * 0.85 + 25).astype(np.uint8)  # less contrast, brighter blacks
        assert title_card.compare_cards(washed_out, signed) == title_card.MATCH
    first_clip = title_card.seen_picture(frames[title + 1])
    assert title_card.compare_cards(first_clip, signed) != title_card.MATCH


def card_frame(tmp_path, player: dict, *filters: str) -> np.ndarray:
    """A title card as a copy shows it: drawn, saved as video with these ffmpeg options, read back."""
    png, clean, copy = tmp_path / "card.png", tmp_path / "clean.mp4", tmp_path / "copy.mp4"
    overlays.title_card((1280, 720), player, "localhost:3000/v/k3j9x2m4qa").save(png)
    reel_render.render_title(png, clean, Fraction(30), 15)
    m5.transform(clean, copy, *filters)
    return m5.read_frames(copy)[5]


GOOD, TERRIBLE = ("-crf", "28"), ("-vf", "scale=320:180", "-crf", "46")
CROPPED = ("-vf", "crop=iw*0.96:ih*0.96,scale=1280:720", "-crf", "20")


@pytest.mark.parametrize(
    "change, copy, expected",
    [
        ({}, GOOD, "match"),
        ({"name": "Juan Martínez"}, GOOD, "changed"),
        ({"number": "7"}, GOOD, "changed"),
        ({}, TERRIBLE, "unclear"),  # the right card, but too smeared to read: not an accusation
        ({"number": "7"}, TERRIBLE, "unclear"),
        ({"name": "Juan Martínez"}, TERRIBLE, "unclear"),
        ({"name": "Marco Delgado"}, TERRIBLE, "changed"),  # so different that it shows anyway
        ({}, CROPPED, "unclear"),
    ],
)
def test_comparing_title_cards(tmp_path, change, copy, expected):
    signed = fp.shrink(card_frame(tmp_path, PLAYER, "-crf", "16"))
    seen = title_card.seen_picture(card_frame(tmp_path, {**PLAYER, **change}, *copy))
    assert title_card.compare_cards(seen, signed) == expected


def test_another_athletes_card_is_not_the_same_card(tmp_path, game):
    """A reel for someone else: the same layout and colors, other words on it."""
    other = dict(m5.PLAYER, name="Ava Chen", number="7")
    store = game.store
    with m5.client_for(store) as client:
        reel = client.post(
            f"/api/videos/{game.video_id}/reels", json={"player": other, "play_ids": ["p1"]}
        ).json()
        path = tmp_path / "other.mp4"
        path.write_bytes(client.get(f"/api/reels/{reel['reel_id']}/reel.mp4").content)
    theirs = title_card.seen_picture(m5.read_frames(path)[5])
    ours = title_card.picture_from_text(game.verify["a"]["manifest"]["reel"]["title_card"]["picture"])
    assert title_card.compare_cards(theirs, ours) == title_card.CHANGED


# --- Drawn cards, in every shape ---

SHAPES = [(1280, 720), (640, 360), (960, 720), (406, 720), (720, 1280)]
ADDRESSES = ["k3j9x2m4qa", "iiiiiiiiii", "mwmwmwmwmw"]  # any address, the narrowest and the widest
NAMES = ["Ava Chen", "Marco Delgado", "Alexandria Konstantinopoulou"]


def drawn_card(size: tuple[int, int], reel_id: str = ADDRESSES[0], **change) -> np.ndarray:
    card = overlays.title_card(size, {**PLAYER, **change}, f"localhost:3000/v/{reel_id}").convert("RGB")
    return np.asarray(card)[:, :, ::-1].copy()


def answer(copy: np.ndarray, size: tuple[int, int], **signed_player) -> str:
    """What the checker says when `copy` is shown and this athlete's own card was signed."""
    return title_card.compare_cards(
        title_card.seen_picture(copy), fp.shrink(drawn_card(size, **signed_player))
    )


@pytest.mark.parametrize("address", ADDRESSES)
@pytest.mark.parametrize("size", SHAPES)
@pytest.mark.parametrize(
    "change",
    [
        {"name": "Ava Chen", "number": "7"},
        {"name": "Juan Martínez"},
        {"number": "", "position": "", "grad_year": None},
    ],
)
def test_a_card_from_another_reel_is_changed_whatever_its_address_is(size, address, change):
    """Every reel has its own random address on the card. It must not decide what we say about the name."""
    assert answer(drawn_card(size, address, **change), size) == title_card.CHANGED


@pytest.mark.parametrize("size", SHAPES)
@pytest.mark.parametrize("address", ADDRESSES[1:])
def test_the_same_athletes_other_reel_has_the_same_card(size, address):
    """Only its address is different, and nobody changed anything."""
    assert answer(drawn_card(size, address), size) == title_card.MATCH


def cropped(top: float = 0, bottom: float = 0, left: float = 0, right: float = 0):
    def crop(card: np.ndarray) -> np.ndarray:
        height, width = card.shape[:2]
        rows = slice(round(height * top), height - round(height * bottom))
        return card[rows, round(width * left) : width - round(width * right)].copy()

    return crop


def moved(right: float, down: float, turn: float = 0):
    """The whole picture moved by a part of its height, and turned by some degrees."""

    def move(card: np.ndarray) -> np.ndarray:
        height, width = card.shape[:2]
        how = cv2.getRotationMatrix2D((width / 2, height / 2), turn, 1)
        how[:, 2] += (right * height, down * height)
        return cv2.warpAffine(card, how, (width, height), borderMode=cv2.BORDER_REPLICATE)

    return move


def white_corners(card: np.ndarray) -> np.ndarray:
    height, width = card.shape[:2]
    inside = Image.new("L", (width, height), 0)
    ImageDraw.Draw(inside).rounded_rectangle((0, 0, width - 1, height - 1), radius=height // 20, fill=255)
    return np.where(np.asarray(inside)[:, :, None] > 0, card, 255).astype(np.uint8)


def app_mark(card: np.ndarray) -> np.ndarray:
    height, width = card.shape[:2]
    image = Image.fromarray(card)
    corner = (round(width * 0.985), round(height * 0.985))
    mark_font = overlays.font(max(8, height // 22), bold=True)
    ImageDraw.Draw(image).text(corner, "VidEdit", font=mark_font, fill=(235, 235, 235), anchor="rb")
    return np.asarray(image)


@pytest.mark.parametrize("name", [PLAYER["name"], "WILHELMINA MCWILLIAMS"])
@pytest.mark.parametrize("size", SHAPES)
@pytest.mark.parametrize(
    "edit",
    [
        cropped(top=0.02),
        cropped(top=0.04),
        cropped(left=0.01, right=0.01),
        cropped(left=0.04),
        cropped(top=0.03, bottom=0.03),
        moved(0, 0.008),
        moved(0.01, 0, turn=1),
        white_corners,
        app_mark,
    ],
)
def test_an_honest_copy_that_moved_or_got_a_mark_is_not_called_changed(size, name, edit):
    """Phones and apps crop a little, round the corners and add their own mark. That isn't another card."""
    assert answer(edit(drawn_card(size, name=name)), size, name=name) != title_card.CHANGED


def words_moved(card: np.ndarray, right: float, down: float) -> np.ndarray:
    """Only the words "Verified by ClipIt" moved (by a part of the height), nothing else."""
    height = len(card)
    top, bottom = round(height * 0.866), round(height * 0.931)
    words, card = np.roll(card[top:bottom], round(right * height), axis=1), card.copy()
    card[top:bottom] = card[2, 2]  # the plain background
    top += round(down * height)
    card[top : top + len(words)] = words
    return card


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("size", SHAPES)
@pytest.mark.parametrize("right, down", [(0, -0.0045), (0, 0.006), (0.0125, 0)])
def test_moving_the_fixed_words_does_not_hide_another_name(size, name, right, down):
    """The words tell us how bad a copy is. Moving them a bit must not make a sharp forgery look bad."""
    forged = words_moved(drawn_card(size, name=name), right, down)
    assert answer(forged, size) == title_card.CHANGED


@pytest.mark.parametrize("size", SHAPES)
def test_another_name_on_a_cropped_card_is_still_changed(size):
    forged = cropped(top=0.02)(drawn_card(size, name="Marco Delgado"))
    assert answer(forged, size) == title_card.CHANGED


@pytest.mark.parametrize("size", SHAPES)
def test_the_fixed_words_look_the_same_on_every_card(size):
    """compare_cards uses them to find out how bad a copy is, so nothing may push them around."""
    cards = [fp.shrink(drawn_card(size, address)) for address in ADDRESSES]
    cards.append(fp.shrink(drawn_card(size, "a", name="Bo", position="")))
    words = [card[title_card.WORDS_ROWS].astype(int) for card in cards]
    assert all(np.abs(other - words[0]).max() <= 1 for other in words[1:])
    assert np.ptp(words[0]) > 60  # and they really are in these rows


@pytest.mark.parametrize("size", [*SHAPES, (128, 128), (3840, 2160)])
def test_everything_about_the_athlete_is_in_the_details_rows(size):
    """Only these rows can make a card "changed", so nothing about the athlete may be outside them."""
    full = fp.shrink(drawn_card(size, name="Alexandria Konstantinopoulou")).astype(int)
    bare = fp.shrink(drawn_card(size, name="|", number="", position="", grad_year=None)).astype(int)
    different = np.flatnonzero(np.abs(full - bare).max(axis=1) > 2)
    rows = title_card.DETAILS_ROWS
    assert rows.start <= different.min() and different.max() < rows.stop
