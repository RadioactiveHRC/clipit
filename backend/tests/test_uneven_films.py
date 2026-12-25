"""Phones record fewer frames a second when it gets dark, so a film's frames aren't always evenly spaced.

Found on real footage: ClipIt worked out a frame's time as (its number / the average frame rate). On a film
that slowed down halfway, that clock was up to 6.6 seconds off.

The film here is a clock: a white block that moves 40 pixels a second, so every picture says when it was
taken.
"""

import subprocess

import cv2
import numpy as np
import pytest

from clipit import media
from clipit.detection_pass import run_detection_pass
from tests.videos import make_test_video

SECONDS, SLOWS_DOWN_AT = 16, 8  # 20 frames a second, then 5 frames a second
PIXELS_PER_SECOND = 40
BLOCK = 8


def draw_clock(frame, index, t):
    frame[:] = 0
    x = round(t * PIXELS_PER_SECOND)
    cv2.rectangle(frame, (x, 100), (x + BLOCK - 1, 260), (255, 255, 255), -1)


def time_shown(frame: np.ndarray) -> float:
    """When this picture was taken, read from where the white block is."""
    columns = np.flatnonzero(frame[120:240].mean(axis=(0, 2)) > 128)
    return float(columns.mean() - (BLOCK - 1) / 2) / PIXELS_PER_SECOND


@pytest.fixture(scope="module")
def clock_film(tmp_path_factory):
    folder = tmp_path_factory.mktemp("clock")
    even = make_test_video(folder / "even.mp4", seconds=SECONDS, fps=20, draw=draw_clock, use_ffmpeg=True)
    uneven = folder / "uneven.mp4"
    keep = f"select='if(lt(t,{SLOWS_DOWN_AT}),1,not(mod(n,4)))'"
    # (ffmpeg keeps the frames' own times in an MP4 unless it is told to even them out.)
    subprocess.run([media.ffmpeg_exe(), "-v", "error", "-i", str(even), "-vf", keep, str(uneven)], check=True)
    return uneven


def test_the_test_film_really_is_uneven(clock_film):
    info = media.probe_video(clock_film)
    assert 12 < info["fps"] < 13.5  # an average: no part of the film really runs at this speed


@pytest.mark.parametrize("t", [0.0, 3.0, 7.9, 8.5, 12.05, 15.0, 15.7])
def test_a_moment_shows_the_picture_from_that_moment(clock_film, t):
    shown = time_shown(media.read_frame_at(clock_film, t))
    gap = 0.05 if t < SLOWS_DOWN_AT else 0.2  # the picture stays on screen until the next one
    assert t - gap - 0.03 <= shown <= t + 0.03


def test_the_detection_pass_knows_when_every_frame_was_taken(clock_film):
    seen = []

    def look(frame):
        seen.append(time_shown(frame))
        return [], []

    data = run_detection_pass(clock_film, detector=look)
    assert [frame["t"] for frame in data["frames"]] == pytest.approx(seen, abs=0.03)
