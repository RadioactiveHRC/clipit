"""Draw the reel's title card and the small "Verified by ClipIt" badge with Pillow.

SECURITY: everything the athlete typed (name, number, position) is drawn HERE, into a picture.
It never goes into an ffmpeg command line or filter, where a sneaky name could act as a command.
ffmpeg only ever sees the finished PNG files.

Fonts: Pillow's built-in font (ImageFont.load_default) only has plain English letters, so "José"
would show up as "Jos□". We prefer DejaVu Sans, which ships inside matplotlib (installed with
ultralytics) and has accents, Greek and Cyrillic. We find it through the matplotlib package, never
through a system font folder, and fall back to Pillow's font if it isn't there.
"""

from __future__ import annotations

import importlib.util
import unicodedata
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

Font = ImageFont.FreeTypeFont | ImageFont.ImageFont
RGBA = tuple[int, int, int, int]

SLATE_900, SLATE_800 = (15, 23, 42), (30, 41, 59)
SLATE_200, SLATE_400 = (226, 232, 240), (148, 163, 184)
EMERALD, EMERALD_LIGHT = (16, 185, 129), (110, 231, 183)
WHITE = (255, 255, 255)

BADGE_MAX_AREA = 0.04  # the badge must cover less than 4% of the frame (Milestone 5 compares frames)
BADGE_ALPHA = 115  # the pill is only 45% dark: readable, yet the play behind it still shows


@cache
def _dejavu_folder() -> Path | None:
    spec = importlib.util.find_spec("matplotlib")
    if spec is None or not spec.submodule_search_locations:
        return None
    folder = Path(next(iter(spec.submodule_search_locations))) / "mpl-data" / "fonts" / "ttf"
    return folder if (folder / "DejaVuSans.ttf").is_file() else None


@cache
def font(size: int, bold: bool = False) -> Font:
    """A scalable font of this pixel size (DejaVu Sans if available, else Pillow's own)."""
    folder = _dejavu_folder()
    if folder is not None:
        path = folder / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def _glyph(font_: Font, char: str) -> tuple[tuple[int, int], bytes]:
    """The picture the font draws for one character: its size and its pixels."""
    mask = font_.getmask(char)
    return mask.size, np.asarray(mask).tobytes()


def _missing(font_: Font, char: str) -> bool:
    """True if the font has no drawing for this character (it would show an empty box)."""
    if char.isspace():
        return False
    # A font draws every character it doesn't have as the same "missing" box. U+E000 is a
    # private-use character that no font draws, so its picture IS that box.
    return _glyph(font_, char) == _glyph(font_, "\ue000")


def drawable(text: str, font_: Font) -> str:
    """Swap characters the font can't draw for their plain letter when there is one ("é" -> "e")."""
    out = []
    for char in text:
        if _missing(font_, char):
            plain = unicodedata.normalize("NFKD", char)[0]
            char = plain if plain != char and not _missing(font_, plain) else char
        out.append(char)
    return "".join(out)


def undrawable(text: str, bold: bool = False) -> list[str]:
    """The characters of `text` the title card would show as empty boxes (after "é" -> "e" swaps)."""
    font_ = font(40, bold)  # which characters a font has doesn't depend on the size
    return [char for char in drawable(text, font_) if _missing(font_, char)]


def _text_width(draw: ImageDraw.ImageDraw, text: str, font_: Font) -> float:
    return draw.textlength(text, font=font_)


def _fitted(draw: ImageDraw.ImageDraw, text: str, size: int, max_width: float, bold: bool) -> Font:
    """The biggest font, up to `size`, that fits the text in max_width (long names shrink)."""
    while size > 8:
        candidate = font(size, bold)
        if _text_width(draw, drawable(text, candidate), candidate) <= max_width:
            return candidate
        size = int(size * 0.92)
    return font(8, bold)


def draw_check(draw: ImageDraw.ImageDraw, x: float, y: float, size: float, color, width: int) -> None:
    """A check mark drawn with two lines (no font needed), inside a size x size square at (x, y)."""
    points = [(x + a * size, y + b * size) for a, b in ((0.2, 0.52), (0.42, 0.74), (0.8, 0.3))]
    draw.line(points, fill=color, width=max(1, width), joint="curve")


def details_line(number: str, position: str, grad_year: int | None) -> str:
    """ "#23 · Point Guard · Class of 2027", leaving out whatever is empty."""
    parts = [f"#{number}" if number else "", position, f"Class of {grad_year}" if grad_year else ""]
    return " · ".join(part for part in parts if part)


NOTE = "Every clip links back to the full game film"
VERIFIED = "Verified by ClipIt"


def title_card(size: tuple[int, int], player: dict, short_url: str) -> Image.Image:
    """The first 3 seconds of the reel: who this is, and how to check every clip."""
    width, height = size
    image = Image.new("RGB", size, SLATE_900)
    draw = ImageDraw.Draw(image)
    unit = height / 720  # every size below is for a 720 px tall card, scaled to this one
    max_text = width * 0.86

    # The lines, top to bottom: big name, "#23 · Point Guard · Class of 2027", the promise.
    lines: list[tuple[str, Font, tuple[int, int, int]]] = []
    name_font = _fitted(draw, player["name"], round(78 * unit), max_text, bold=True)
    lines.append((drawable(player["name"], name_font), name_font, WHITE))
    details = details_line(player["number"], player["position"], player["grad_year"])
    if details:
        detail_font = _fitted(draw, details, round(34 * unit), max_text, bold=False)
        lines.append((drawable(details, detail_font), detail_font, SLATE_200))
    lines.append((NOTE, _fitted(draw, NOTE, round(24 * unit), max_text, bold=False), SLATE_400))

    # Center the block of lines, on a lighter band with an emerald accent line above the name.
    gap = round(22 * unit)
    heights = [draw.textbbox((0, 0), text, font=f, anchor="la")[3] for text, f, _ in lines]
    block = sum(heights) + gap * (len(lines) - 1)
    y = (height - block) / 2
    draw.rectangle((0, y - 3 * gap, width, y + block + 2 * gap), fill=SLATE_800)
    accent_w, accent_h = round(width * 0.08), max(2, round(6 * unit))
    accent_y = y - 1.6 * gap
    draw.rectangle(
        ((width - accent_w) / 2, accent_y, (width + accent_w) / 2, accent_y + accent_h), fill=EMERALD
    )
    for (text, f, color), line_height in zip(lines, heights, strict=True):
        draw.text((width / 2, y), text, font=f, fill=color, anchor="ma")
        y += line_height + gap

    _draw_footer(draw, size, short_url, max_text)
    return image


def _draw_footer(draw: ImageDraw.ImageDraw, size: tuple[int, int], short_url: str, max_text: float) -> None:
    """The bottom of the title card: a check mark and "Verified by ClipIt", and the reel's address below.

    The words have a line of their own, so they are in exactly the same place on every card. On one line with
    the address, a wide address pushed them aside. title_card.py needs them to stay where they are.
    """
    width, height = size
    unit, color = height / 720, EMERALD_LIGHT
    check, space = round(30 * unit), 10 * unit
    words_font = _fitted(draw, VERIFIED, round(24 * unit), max_text - check - space, bold=False)
    x = (width - (check + space + _text_width(draw, VERIFIED, words_font))) / 2
    top = height - round(88 * unit)
    draw.ellipse((x, top, x + check, top + check), fill=EMERALD)
    draw_check(draw, x, top, check, WHITE, round(3 * unit))
    draw.text((x + check + space, top + check / 2), VERIFIED, font=words_font, fill=color, anchor="lm")
    url_font = _fitted(draw, short_url, round(24 * unit), max_text, bold=False)
    draw.text((width / 2, height - round(36 * unit)), short_url, font=url_font, fill=color, anchor="mm")


def badge(frame: tuple[int, int], short_url: str) -> Image.Image:
    """The small see-through pill stamped in the bottom-right corner of every clip.

    It is sized from the frame height and kept small (under 4% of the frame), because Milestone 5
    recognises reel frames by comparing them with the original film.
    """
    unit = frame[1] / 720
    title_font = font(max(9, round(15 * unit)), bold=True)
    url_font = font(max(8, round(12 * unit)))
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    pad = max(4, round(8 * unit))
    check = max(10, round(22 * unit))
    line_gap = max(1, round(2 * unit))
    title_h = probe.textbbox((0, 0), VERIFIED, font=title_font, anchor="lt")[3]
    url_h = probe.textbbox((0, 0), short_url, font=url_font, anchor="lt")[3]
    text_w = max(probe.textlength(VERIFIED, font=title_font), probe.textlength(short_url, font=url_font))
    height = max(check, title_h + line_gap + url_h) + 2 * pad
    width = round(pad + check + pad + text_w + pad + height / 4)

    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=height // 2, fill=(*SLATE_900, BADGE_ALPHA))
    cx = pad + round(height / 8)
    cy = (height - check) / 2
    draw.ellipse((cx, cy, cx + check, cy + check), fill=(*EMERALD, 230))
    draw_check(draw, cx, cy, check, (*WHITE, 255), max(1, round(2.5 * unit)))
    text_x = cx + check + pad
    text_y = (height - (title_h + line_gap + url_h)) / 2
    draw.text((text_x, text_y), VERIFIED, font=title_font, fill=(*WHITE, 235), anchor="lt")
    url_y = text_y + title_h + line_gap
    draw.text((text_x, url_y), short_url, font=url_font, fill=(*SLATE_200, 220), anchor="lt")
    # On a tiny video even the smallest readable text is too big: shrink the whole badge to fit.
    if badge_fraction(frame, image.size) > BADGE_MAX_AREA * 0.9:
        scale = (BADGE_MAX_AREA * 0.9 / badge_fraction(frame, image.size)) ** 0.5
        smaller = (max(1, int(width * scale)), max(1, int(height * scale)))
        image = image.resize(smaller, Image.Resampling.LANCZOS)
    return image


def badge_position(frame: tuple[int, int], badge_size: tuple[int, int]) -> tuple[int, int]:
    """Top-left corner for the badge: bottom-right of the frame, a small margin in from the edges."""
    margin = max(6, round(16 * frame[1] / 720))
    return frame[0] - badge_size[0] - margin, frame[1] - badge_size[1] - margin


def badge_fraction(frame: tuple[int, int], badge_size: tuple[int, int]) -> float:
    """How much of the frame the badge covers (0..1)."""
    return badge_size[0] * badge_size[1] / (frame[0] * frame[1])
