"""What is sharp on a blurred verify page: only the athlete, and nobody when we don't know where they are."""

from fractions import Fraction

import cv2
import numpy as np
import pytest

from clipit import media, reel_render
from clipit.blur_plan import (
    MAX_PERSON_ROWS,
    MIN_SOFT_DOTS,
    SOFT_ROWS,
    FramePlan,
    Look,
    head_of,
    make_looks,
    plan_frame,
    shown_times,
)
from clipit.blur_render import draw_soft
from clipit.fingerprint import frame_phash, hamming
from clipit.tracking import Person, SampledFrame
from tests.test_uneven_films import clock_film, time_shown  # noqa: F401  (clock_film is a fixture)

W, H = 640, 360
YOU = (0.40, 0.30, 0.50, 0.70)
FAR_AWAY = (0.80, 0.30, 0.90, 0.60)


def plan_at(looks: list[Look], t: float):
    return plan_frame(looks, [look.t for look in looks], t)


def look(t: float, you, others=()) -> Look:
    """A moment with nobody close to the camera."""
    return Look(t, you, list(others), close=[], biggest=0.3)


def one_look(you, others=()) -> list[Look]:
    return [look(0.0, you, others)]


def checkerboard(width: int = W, height: int = H, square: int = 3) -> np.ndarray:
    """The finest pattern there is to see: whatever got soft turns gray, whatever stayed sharp doesn't."""
    ys, xs = np.mgrid[0:height, 0:width]
    squares = ((xs // square + ys // square) % 2 * 255).astype(np.uint8)
    return cv2.cvtColor(squares, cv2.COLOR_GRAY2BGR)


def around(picture: np.ndarray, x: float, y: float) -> np.ndarray:
    """A small square of the picture around (x, y), given in fractions."""
    row, column = round(y * picture.shape[0]), round(x * picture.shape[1])
    return picture[max(row - 6, 0) : row + 7, max(column - 6, 0) : column + 7]


def contrast(picture: np.ndarray, x: float, y: float) -> float:
    area = around(picture, x, y)
    return float(area.max()) - float(area.min())


def is_sharp(picture: np.ndarray, film: np.ndarray, x: float, y: float) -> bool:
    return bool(np.array_equal(around(picture, x, y), around(film, x, y)))


# --- Where is the athlete? ---


def test_the_athletes_box_moves_smoothly_between_two_looks():
    looks = [look(1.0, (0.10, 0.2, 0.20, 0.6), []), look(1.1, (0.14, 0.2, 0.24, 0.6), [])]
    assert plan_at(looks, 1.0).you == pytest.approx((0.10, 0.2, 0.20, 0.6))
    assert plan_at(looks, 1.025).you == pytest.approx((0.11, 0.2, 0.21, 0.6))
    assert plan_at(looks, 1.075).you == pytest.approx((0.13, 0.2, 0.23, 0.6))


def test_nobody_is_sharp_while_the_athlete_is_lost():
    looks = [
        look(1.0, YOU, []),
        look(1.1, None, [YOU]),
        look(1.2, None, [YOU]),
        look(1.3, YOU, []),
    ]
    assert plan_at(looks, 1.04).you == YOU  # closest to a look where we knew
    assert plan_at(looks, 1.1).you is None
    assert plan_at(looks, 1.16).you is None
    assert plan_at(looks, 1.27).you == YOU


def test_the_sharp_oval_never_slides_across_other_people():
    """The tracker lost you and found you somewhere else: jump there, don't glide over whoever is between."""
    here, there = (0.1, 0.3, 0.2, 0.7), (0.7, 0.3, 0.8, 0.7)
    looks = [look(1.0, here, []), look(1.1, there, [])]
    assert plan_at(looks, 1.04).you == here
    assert plan_at(looks, 1.06).you == there


def test_the_oval_keeps_up_with_a_sprint_on_a_slow_film():
    """With few pictures a second, a fast runner's boxes don't touch from look to look. If the tracker gave
    both the same number it's still the same person, so the oval moves along instead of waiting behind."""
    here, there = (0.1, 0.3, 0.2, 0.7), (0.3, 0.3, 0.4, 0.7)
    looks = [look(1.0, here), look(1.2, there)]
    for moment in looks:
        moment.your_id = 7
    assert plan_at(looks, 1.05).you == pytest.approx((0.15, 0.3, 0.25, 0.7))
    looks[1].your_id = 8
    assert plan_at(looks, 1.05).you == here


def test_the_looks_remember_the_trackers_number():
    looks = make_looks(*detections_of([], []), [{"box": [0, 0, 20, 50], "track_id": 7}, {"box": None}])
    assert [look.your_id for look in looks] == [7, None]


def test_a_long_hole_in_the_looks_means_we_dont_know():
    """A phone film can skip a second. By then the athlete is somewhere else."""
    looks = [look(1.0, YOU, []), look(2.0, YOU, [])]
    assert plan_at(looks, 1.1).you == YOU
    assert plan_at(looks, 1.5).you is None
    assert plan_at(looks, 9.0).you is None  # long after the last look


# --- Who else is there, and how close to the camera? ---


def detections_of(*frames: list[list[float]]) -> tuple[dict, list[SampledFrame]]:
    """What the detection pass saved for a 200 x 100 film, from the boxes of each look."""
    looks = [
        SampledFrame(n / 10, [Person(tuple(box), 0.9, None, None) for box in boxes], balls=[])
        for n, boxes in enumerate(frames)
    ]
    return {"width": 200, "height": 100}, looks


def test_the_athletes_own_detection_is_not_somebody_else():
    you, other = [40, 10, 60, 60], [10, 10, 20, 40]
    looks = make_looks(*detections_of([you, other], [you, other]), [{"box": [41, 10, 61, 60]}, {"box": None}])
    assert looks[0].you == pytest.approx((0.205, 0.1, 0.305, 0.6))
    assert looks[0].others == [(0.05, 0.1, 0.1, 0.4)]
    assert looks[0].biggest == pytest.approx(0.3)  # the other person is 30 of the film's 100 rows tall
    # While the athlete is lost we can't tell who is who, so everybody counts as somebody else.
    assert looks[1].you is None and len(looks[1].others) == 2


def test_a_track_and_detections_that_dont_belong_together_are_refused():
    with pytest.raises(ValueError):
        make_looks(*detections_of([], []), [{"box": None}])


def test_somebody_close_to_the_camera_gets_an_extra_strong_blur():
    small, big = [150, 30, 160, 55], [20, 10, 50, 90]  # 25 and 80 of the film's 100 rows tall
    frames = [[small, big] if n == 20 else [small] for n in range(41)]
    looks = make_looks(*detections_of(*frames), [{"box": None}] * 41)
    assert plan_at(looks, 0.5).close == [] and plan_at(looks, 3.5).close == []
    for t in (1.6, 2.0, 2.4):  # half a second around the one look that saw them, in case YOLO blinks
        plan = plan_at(looks, t)
        assert 0.8 * plan.close_rows <= MAX_PERSON_ROWS
        ((x1, y1, x2, y2),) = plan.close
        assert x1 < 0.10 and y1 < 0.10 and x2 > 0.25 and y2 > 0.90  # a bit bigger than their box


def test_a_spectator_cut_off_at_the_shoulders_counts_as_close():
    """Somebody in the front row: only a head and shoulders in the picture, so the box is wide and short.
    Going by its height, ClipIt took them for a small player and left their face recognizable."""
    standing, front_row = [10, 10, 20, 35], [100, 75, 130, 100]  # both boxes are 25 rows tall
    small, close = make_looks(*detections_of([standing], [front_row]), [{"box": None}, {"box": None}])
    assert small.biggest == pytest.approx(0.25) and not small.close
    assert close.biggest == pytest.approx(0.75) and len(close.close) == 1


@pytest.mark.parametrize("size", [(1280, 720), (406, 720), (720, 406), (720, 720)])
def test_the_checker_recognizes_a_picture_with_somebody_huge_in_it(size):
    """People download the blurred reel and check it. Calling it altered would accuse an honest athlete.

    One person fills the picture, so all of it gets the strongest blur there is. The pictures are soft random
    hills: exactly the broad patterns a fingerprint looks at, and none of the detail it ignores.
    """
    looks = make_looks(*detections_of([[0, 0, 200, 100]]), [{"box": None}])
    plan = plan_at(looks, 0.0)
    bits = []
    for seed in range(60):
        hills = np.random.default_rng(seed).integers(0, 256, (12, 12, 3), np.uint8)
        film = cv2.resize(hills, size, interpolation=cv2.INTER_CUBIC)
        bits.append(hamming(frame_phash(film), frame_phash(draw_soft(film, plan))))
    # Real film is harder than these hills, and an app compresses the copy on top, so stay far below the limit
    # of 8. Without putting the broad patterns back it was 1.2 to 1.9 bits here, and honest copies failed.
    assert max(bits) <= 2 and np.mean(bits) < 0.4, bits


# --- The picture ---


def test_only_the_athlete_is_sharp():
    film = checkerboard()
    picture = draw_soft(film, plan_at(one_look(YOU, [FAR_AWAY]), 0.0))
    assert picture.shape == film.shape
    assert is_sharp(picture, film, 0.45, 0.35) and is_sharp(picture, film, 0.45, 0.5)
    for x, y in ((0.85, 0.35), (0.85, 0.5), (0.1, 0.1), (0.45, 0.9), (0.3, 0.5)):
        assert contrast(film, x, y) == 255 and contrast(picture, x, y) < 25, (x, y)


def test_a_person_nobody_detected_is_soft_too():
    """The whole point: YOLO misses people, so being missed must not make somebody visible."""
    picture = draw_soft(checkerboard(), plan_at(one_look(YOU), 0.0))
    assert contrast(picture, 0.85, 0.35) < 25


def test_only_the_people_close_to_the_camera_get_the_extra_blur():
    """One parent in the front row shouldn't make the whole play impossible to follow."""
    film = np.zeros((H, W, 3), np.uint8)
    film[:, (np.arange(W) // 16) % 2 == 0] = 255  # stripes wide enough to survive the normal blur
    parent = (0.7, 0.5, 1.0, 1.0)
    plan = plan_at([Look(0.0, None, [parent], close=[parent], biggest=1.4)], 0.0)
    picture = draw_soft(film, plan)
    assert contrast(picture, 0.85, 0.75) < 25 < 100 < contrast(picture, 0.3, 0.75)


def test_the_extra_blur_has_no_hard_edge():
    """Sharp-edged boxes that jump around look like a broken video, and draw the eye to those people."""
    film = np.zeros((H, W, 3), np.uint8)
    film[:, (np.arange(W) // 16) % 2 == 0] = 255  # upright stripes: only a box's edge can differ up and down
    parent = (0.4, 0.4, 0.7, 0.8)
    picture = draw_soft(film, FramePlan(None, close=[parent], close_rows=20)).astype(int)
    assert np.abs(np.diff(picture, axis=0)).max() < 25  # with a hard edge: over 100


def test_nothing_is_sharp_while_the_athlete_is_lost():
    picture = draw_soft(checkerboard(), plan_at(one_look(None, [YOU]), 0.0))
    assert max(contrast(picture, x / 10, y / 10) for x in range(1, 10) for y in range(1, 10)) < 25


@pytest.mark.parametrize("rows", [SOFT_ROWS, MIN_SOFT_DOTS])
def test_many_soft_frames_dont_add_up_to_a_sharp_one(rows):
    """On real film, 70 soft frames of a moving camera could be combined until jersey numbers were readable:
    a plain shrink leaves a little fine detail in every frame, and a different bit in each one. So the
    same pattern, moved by a few pixels, has to give the same gray every time."""
    dot = H // rows
    ys, xs = np.mgrid[0:H, 0 : W + dot]
    stripes = np.where(xs % round(dot * 1.5) < dot * 0.75, 255, 0).astype(np.uint8)  # finer than two dots
    wide = cv2.cvtColor(stripes, cv2.COLOR_GRAY2BGR)
    middle = (slice(H // 3, 2 * H // 3), slice(W // 3, 2 * W // 3))  # (away from the edges)
    plan = FramePlan(None, close=[(0, 0, 1, 1)] if rows < SOFT_ROWS else [], close_rows=rows)
    soft = [draw_soft(wide[:, shift : shift + W].copy(), plan)[middle] for shift in range(dot)]
    assert max(int(picture.max()) - int(picture.min()) for picture in soft) <= 6


def test_a_head_next_to_the_athlete_is_soft_but_never_the_athletes_own():
    film = checkerboard()
    neighbor = (0.36, 0.36, 0.44, 0.75)  # stands half in front of you: their head is on your shoulder
    x1, y1, x2, y2 = head_of(neighbor)
    picture = draw_soft(film, plan_at(one_look(YOU, [neighbor]), 0.0))
    assert contrast(picture, (x1 + x2) / 2, (y1 + y2) / 2) < 25
    assert is_sharp(picture, film, 0.45, 0.55)
    behind = (0.41, 0.31, 0.51, 0.71)  # right behind you: both heads are in the same place
    picture = draw_soft(film, plan_at(one_look(YOU, [behind]), 0.0))
    assert is_sharp(picture, film, 0.45, 0.35)


@pytest.mark.parametrize("you", [(0.0, 0.0, 0.05, 0.2), (0.95, 0.8, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0)])
def test_the_athlete_at_the_edge_of_the_picture(you):
    film = checkerboard()
    picture = draw_soft(film, plan_at(one_look(you), 0.0))
    assert is_sharp(picture, film, (you[0] + you[2]) / 2, (you[1] + you[3]) / 2)


@pytest.mark.parametrize("size", [(360, 640), (128, 72), (64, 48), (1280, 720)])
def test_any_picture_size_works(size):
    film = checkerboard(*size)
    assert draw_soft(film, plan_at(one_look(YOU, [FAR_AWAY]), 0.0)).shape == film.shape


# --- Which moment of the film does a clip's frame show? ---


@pytest.mark.parametrize("start", [0.0, 3.0, 7.0, 9.1])
def test_the_blur_knows_which_moment_of_an_uneven_film_every_frame_shows(clock_film, tmp_path, start):  # noqa: F811
    """A clip has an even frame rate even if the film hasn't: ffmpeg repeats and drops pictures. Counting
    frames would put the sharp oval where the athlete was a moment earlier."""
    rate = Fraction(20)
    source_rate, count = reel_render.read_rate(clock_film)
    plan = reel_render.plan_clip("p1", start, start + 4, source_rate, rate, count)
    clip = tmp_path / "clip.mp4"
    reel_render.render_clip(clock_film, plan, source_rate, (W, H), rate, None, None, False, clip)
    pictures = media.picture_times(clock_film, plan.source_start - 0.5 / float(source_rate), 4)
    expected = shown_times(pictures, plan.out_frames, rate)
    cap = cv2.VideoCapture(str(clip))
    shown = [time_shown(cap.read()[1]) for _ in range(plan.out_frames)]
    cap.release()
    assert expected == pytest.approx(shown, abs=0.03)
