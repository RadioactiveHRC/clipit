"""Check and tidy the athlete's name, number, position and class year for the reel's title card.

Pure functions, so every rule is easy to test. The website checks the same rules first (see
frontend/src/lib/playerInfo.ts); the server checks again because anyone can call the API directly.

This text is only ever DRAWN into a picture (overlays.py). It never goes into an ffmpeg command,
so even a name like "x; rm -rf /" could do no harm, but we refuse it anyway: it isn't a name.
"""

from __future__ import annotations

import re
import unicodedata

from .overlays import undrawable

MAX_NAME, MAX_POSITION = 40, 24
MIN_GRAD_YEAR, MAX_GRAD_YEAR = 2020, 2040
NUMBER = re.compile(r"[0-9]{0,3}")


class PlayerError(ValueError):
    """A plain-English reason the player info can't be used (sent back as a 400)."""


def clean_text(value: object, field: str) -> str:
    """Drop invisible control characters, turn a phone's curly apostrophe into a plain one, join
    accents to their letters (NFC), squeeze repeated spaces and trim the ends.

    Tabs and line breaks count as spaces: text pasted from a spreadsheet has them between two words."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise PlayerError(f"{field} must be text.")
    # Cc = control characters (like a "bell"), Cf = invisible formatting characters
    # (like right-to-left overrides, which can make text display backwards).
    text = re.sub(r"[\t\n\v\f\r]", " ", value)
    text = "".join(ch for ch in text if unicodedata.category(ch) not in ("Cc", "Cf"))
    text = unicodedata.normalize("NFC", text.replace("\u2018", "'").replace("\u2019", "'"))
    return " ".join(text.split())


def _letters_and(text: str, allowed: str) -> bool:
    """True if every character is a letter in any language (or an accent mark on one), or in `allowed`."""
    return all(unicodedata.category(ch)[0] in "LM" or ch in allowed for ch in text)


def _drawable_on_title_card(text: str, field: str, bold: bool) -> None:
    """PlayerError if the title card can't draw this text properly.

    Our font has no Chinese, Japanese, Korean or Indian letters (they'd show as empty boxes), and
    this Pillow can't join Arabic letters or write right to left (they'd come out backwards).
    """
    right_to_left = any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in text)
    if right_to_left or undrawable(text, bold):
        raise PlayerError(
            f"We can't draw some of the letters in your {field} on the title card yet. "
            "Please use Latin, Greek or Cyrillic letters."
        )


def check_player(raw: object) -> dict:
    """The tidied {name, number, position, grad_year}, or PlayerError saying what to fix."""
    if not isinstance(raw, dict):
        raise PlayerError("Send the player as {name, number, position, grad_year}.")
    name = clean_text(raw.get("name"), "Name")
    if not name:
        raise PlayerError("Enter your name. It goes on the title card.")
    if len(name) > MAX_NAME:
        raise PlayerError(f"Keep your name to {MAX_NAME} characters or fewer.")
    if not _letters_and(name, " .'-") or not any(unicodedata.category(ch)[0] == "L" for ch in name):
        raise PlayerError("Use letters, spaces, and . ' - only in your name.")
    _drawable_on_title_card(name, "name", bold=True)  # the name is drawn in bold

    number = raw.get("number")
    if isinstance(number, int) and not isinstance(number, bool):
        number = str(number)
    number = clean_text(number, "Number")
    if not NUMBER.fullmatch(number):
        raise PlayerError("Your number can be up to 3 digits, like 23 (or leave it empty).")

    position = clean_text(raw.get("position"), "Position")
    if len(position) > MAX_POSITION:
        raise PlayerError(f"Keep the position to {MAX_POSITION} characters or fewer.")
    if not _letters_and(position, " /-"):
        raise PlayerError("Use letters, spaces, / and - only in the position, like Point Guard or G/F.")
    _drawable_on_title_card(position, "position", bold=False)

    year = raw.get("grad_year")
    if isinstance(year, float) and year.is_integer():
        year = int(year)
    if year is not None and (not isinstance(year, int) or isinstance(year, bool)):
        raise PlayerError("Class year must be a year like 2027 (or empty).")
    if year is not None and not MIN_GRAD_YEAR <= year <= MAX_GRAD_YEAR:
        raise PlayerError(f"Pick a class year from {MIN_GRAD_YEAR} to {MAX_GRAD_YEAR}.")
    return {"name": name, "number": number, "position": position, "grad_year": year}
