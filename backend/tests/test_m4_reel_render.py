"""Milestone 4: the reel renderer on tricky films (found by the review), checked frame by frame.

Every film here shows its own frame number as a row of black and white blocks (a 10-bit binary
number), so we can read back exactly which frame of the film each reel frame shows.

- 59.94 fps phone film: the reel keeps every 2nd frame (29.97 fps), never drifting by a frame.
- A film whose picture starts 0.2 s after its sound: clips are still cut at the right frame.
"""

import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

from clipit import overlays, reel_render
from clipit.media import ffmpeg_exe
from tests.videos import make_test_video

BITS, BLOCK = 10, 28  # 10 blocks of 28 px: frame numbers up to 1023
SIZE = (320, 180)


def draw_number(frame: np.ndarray, index: int, t: float) -> None:
    """Paint frame `index` as 10 blocks along the top: white = 1, black = 0 (biggest bit first)."""
    for bit in range(BITS):
        on = (index >> (BITS - 1 - bit)) & 1
        x = 10 + bit * (BLOCK + 2)
        frame[10 : 10 + BLOCK, x : x + BLOCK] = 255 if on else 0


def read_number(frame: np.ndarray) -> int:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    value = 0
    for bit in range(BITS):
        x = 10 + bit * (BLOCK + 2)
        value = value * 2 + int(gray[16 : 10 + BLOCK - 6, x + 6 : x + BLOCK - 6].mean() > 128)
    return value


def frames_of(path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while (got := cap.read())[0]:
        frames.append(got[1])
    cap.release()
    return frames


def render(tmp_path, source, plans, source_rate, rate, start=0.0, has_audio=False) -> list[float]:
    size = reel_render.output_size(*SIZE)
    badge = overlays.badge(size, "localhost:3000/v/abcdefghij")
    badge.save(tmp_path / "badge.png")
    title = {"name": "Ana", "number": "", "position": "", "grad_year": None}
    overlays.title_card(size, title, "localhost:3000/v/abcdefghij").save(tmp_path / "title.png")
    return reel_render.render_reel(
        source, source_rate, plans, size=size, rate=rate, title_png=tmp_path / "title.png",
        badge_png=tmp_path / "badge.png", badge_xy=overlays.badge_position(size, badge.size),
        has_audio=has_audio, folder=tmp_path, out=tmp_path / "reel.mp4", start=start,
    )  # fmt: skip


@pytest.mark.parametrize(
    "fps, every", [(Fraction(60000, 1001), 2), (Fraction(60), 2), (Fraction(50), 2), (Fraction(120), 4)]
)
def test_fast_film_keeps_every_nth_frame_exactly(fps, every):
    assert reel_render.output_rate(fps) == fps / every  # 59.94 -> 29.97 (not 30), 50 -> 25
    assert reel_render.output_rate(Fraction(30000, 1001)) == Fraction(30000, 1001)
    assert reel_render.output_rate(Fraction(301, 10)) == Fraction(301, 10)  # "30.1 fps" isn't halved


def test_a_5994_fps_film_maps_every_reel_frame_to_one_film_frame(tmp_path):
    fps = Fraction(60000, 1001)
    source = make_test_video(tmp_path / "film.mp4", 8, float(fps), SIZE, draw=draw_number, use_ffmpeg=True)
    source_rate, count = reel_render.read_rate(source)
    rate = reel_render.output_rate(source_rate)
    plan = reel_render.plan_clip("a", 1.0, 7.5, source_rate, rate, count)  # long enough to drift
    seconds = render(tmp_path, source, [plan], source_rate, rate)
    title_frames = round(seconds[0] * rate)
    shown = [read_number(f) for f in frames_of(tmp_path / "reel.mp4")[title_frames:]]
    assert len(shown) == plan.out_frames
    assert shown == [plan.first_frame + 2 * k for k in range(plan.out_frames)]
    # ...so reel.json's source_end (start + frames / 29.97) is exactly where the clip ends.
    assert plan.source_end == pytest.approx(float((plan.first_frame + 2 * plan.out_frames) / fps))


def late_picture_film(tmp_path) -> tuple:
    """A 30 fps film whose picture starts 0.2 s after its sound (common in some phone videos).
    The sound has one loud click, exactly when film frame 75 is on screen (0.2 + 75/30 = 2.7 s)."""
    silent = make_test_video(tmp_path / "silent.mp4", 6, 30, SIZE, draw=draw_number, use_ffmpeg=True)
    click = "aevalsrc='if(between(t,2.7,2.702),0.9,0)':s=48000:d=6.5"
    film = tmp_path / "film.mp4"
    subprocess.run([
        ffmpeg_exe(), "-y", "-v", "error", "-itsoffset", "0.2", "-i", str(silent), "-f", "lavfi", "-i", click,
        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", str(film),
    ], check=True)  # fmt: skip
    return film, 75


def test_a_film_whose_picture_starts_late_is_still_cut_at_the_right_frame(tmp_path):
    film, click_frame = late_picture_film(tmp_path)
    assert reel_render.video_start(film) == pytest.approx(0.2, abs=1e-3)
    assert read_number(frames_of(film)[60]) == 60  # frame numbers count from the first picture
    source_rate, count = reel_render.read_rate(film)
    plan = reel_render.plan_clip("a", 2.0, 4.0, source_rate, source_rate, count)
    assert plan.first_frame == 60
    seconds = render(tmp_path, film, [plan], source_rate, source_rate, reel_render.video_start(film), True)
    reel_frames = frames_of(tmp_path / "reel.mp4")[round(seconds[0] * 30) :]
    assert [read_number(f) for f in reel_frames[:5]] == [60, 61, 62, 63, 64]  # it used to show 54
    # The sound moved with the picture: the click is heard while frame 75 is on screen.
    pcm = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-i", str(tmp_path / "reel.mp4"), "-ac", "1", "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    loud = np.flatnonzero(np.abs(np.frombuffer(pcm, "<f4")) > 0.3)
    heard_at = loud[0] / 48000 - seconds[0]
    assert heard_at == pytest.approx((click_frame - 60) / 30, abs=0.005)


def test_missing_letters_are_found_even_with_a_huge_font():
    # The check compares glyph pictures; it once packed their size into bytes, which broke at 256 px.
    huge = overlays.font(300, bold=True)
    assert not overlays._missing(huge, "W")
    assert overlays._missing(huge, "李")
    assert overlays.undrawable("José 李", bold=True) == ["李"]


@pytest.mark.parametrize("bold", [False, True])
def test_the_font_is_our_own_file(bold):
    """It used to come out of another package. Newer versions of that package weren't installed any more, and
    then "José" silently became "Jose" on every new computer. So the font has to be in this repo."""
    ours = Path(overlays.__file__).parent
    assert Path(overlays.font(20, bold).path).resolve().is_relative_to(ours)


@pytest.mark.parametrize(
    "name",
    ["José Martínez", "Zoë Müller-Çelik", "Łukasz Đorđević", "Nguyễn Văn An", "Иван Петров", "Γιάννης Παπάς"],
)
def test_names_keep_their_own_letters(name):
    for bold in (False, True):
        assert overlays.undrawable(name, bold) == []
        assert overlays.drawable(name, overlays.font(40, bold)) == name
