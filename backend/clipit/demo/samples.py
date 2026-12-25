"""Three copies of the demo reel to try on "Check a reel": one honest, two edited.

    smaller      the same reel, shrunk and squeezed the way a chat app does it. Should match.
    added-play   a goal that never happened, put in after the first clip. Should be caught.
    other-name   the same plays with somebody else's name on the title card. Should be caught.

The added play even wears ClipIt's badge, copied pixel for pixel. That is the point of the demo: anybody
can copy a badge. Nobody can copy the signed record, because only ClipIt's private key can sign it.
"""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path

from .. import overlays, reel_render
from ..media import ffmpeg_exe
from .film import draw_film
from .story import ADDED_PLAY, Story

# What the checker has to say about each copy. `make demo` checks this before it calls the demo ready.
EXPECTED = {"smaller": "verified", "added-play": "altered", "other-name": "altered"}
OTHER_PLAYER = {"name": "Chris Walker", "number": "10", "position": "Midfielder", "grad_year": 2027}
AUDIO = ["-c:a", "aac", "-b:a", "96k"]


def _ffmpeg(*arguments: str) -> None:
    command = [ffmpeg_exe(), "-nostdin", "-y", "-v", "error", *arguments]
    subprocess.run(command, check=True, capture_output=True)


def _smaller(reel_mp4: Path, out: Path) -> None:
    _ffmpeg("-i", str(reel_mp4), "-vf", "scale=640:-2", "-c:v", "libx264", "-crf", "30", *AUDIO, str(out))


def _other_name(reel: dict, reel_mp4: Path, folder: Path, out: Path) -> None:
    card = folder / "other-card.png"
    overlays.title_card((reel["width"], reel["height"]), OTHER_PLAYER, reel["short_url"]).save(card)
    frames = round(reel["title_card_seconds"] * Fraction(reel["rate"]))
    cover = f"[0:v][1:v]overlay=enable='lt(n,{frames})',format=yuv420p[v]"
    _ffmpeg(
        "-i", str(reel_mp4), "-i", str(card), "-filter_complex", cover, "-map", "[v]", "-map", "0:a",
        *reel_render.VIDEO_SETTINGS, *AUDIO, str(out),
    )  # fmt: skip


def _added_play(reel: dict, reel_mp4: Path, folder: Path, out: Path, story: Story) -> None:
    size, rate = (reel["width"], reel["height"]), Fraction(reel["rate"])
    film, clip = folder / "added-film.mp4", folder / "added-clip.mp4"
    draw_film(story, film)
    badge = overlays.badge(size, reel["short_url"])
    badge.save(folder / "added-badge.png")
    source_rate, frames = reel_render.read_rate(film)
    plan = reel_render.plan_clip(None, 0.0, story.seconds, source_rate, rate, frames)
    reel_render.render_clip(
        film, plan, source_rate, size, rate, folder / "added-badge.png",
        overlays.badge_position(size, badge.size), True, clip,
    )  # fmt: skip
    cut = reel["clips"][0]["reel_end"]  # right where clip 1 ends, so there is no visible jump
    parts = (
        f"[0:v]trim=end={cut},setpts=PTS-STARTPTS[v1];[0:a]atrim=end={cut},asetpts=PTS-STARTPTS[a1];"
        f"[0:v]trim=start={cut},setpts=PTS-STARTPTS[v3];[0:a]atrim=start={cut},asetpts=PTS-STARTPTS[a3];"
        "[1:a]aformat=channel_layouts=stereo[a2];"
        "[v1][a1][1:v][a2][v3][a3]concat=n=3:v=1:a=1[v][a]"
    )
    _ffmpeg(
        "-i", str(reel_mp4), "-i", str(clip), "-filter_complex", parts, "-map", "[v]", "-map", "[a]",
        *reel_render.VIDEO_SETTINGS, "-r", str(rate), *AUDIO, str(out),
    )  # fmt: skip


def make_samples(reel: dict, reel_mp4: Path, folder: Path, added: Story = ADDED_PLAY) -> dict[str, Path]:
    """Make all three copies in `folder` (a scratch folder). Returns {name: file}."""
    files = {name: folder / f"{name}.mp4" for name in EXPECTED}
    _smaller(reel_mp4, files["smaller"])
    _added_play(reel, reel_mp4, folder, files["added-play"], added)
    _other_name(reel, reel_mp4, folder, files["other-name"])
    return files
