"""How the camera moved (camera.py), measured on drawn backgrounds that we move by a known amount.

Also what it is for: a tracker id survives a swinging camera, and a player who stands still isn't "fast".
"""

import cv2
import numpy as np
import pytest

from clipit.bytetrack import ByteTracker
from clipit.camera import CameraMove, CameraWatcher
from clipit.detection_pass import run_detection_pass, to_sampled_frames
from clipit.geometry import center
from clipit.play_scores import raw_speeds
from clipit.tracking import Person, SampledFrame, TrackPoint
from tests.videos import make_test_video

WIDTH, HEIGHT = 1280, 720
RED = [1.0] + [0.0] * 23


def scenery(seed: int = 1) -> np.ndarray:
    """A background with a lot to hold on to, bigger than the picture so the camera can move over it."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(40, 215, size=(60, 100, 3), dtype=np.uint8)
    return cv2.resize(coarse, (2000, 1200), interpolation=cv2.INTER_CUBIC)


def view(world: np.ndarray, x: float, y: float, zoom: float = 1.0, turn: float = 0.0) -> np.ndarray:
    """What a camera sees whose top left corner is at (x, y) of the world."""
    how = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0]]) * zoom
    how[:, 2] = -how[:, :2] @ [x, y]
    return cv2.warpAffine(world, how, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)


def with_person(picture: np.ndarray, box: tuple[int, int, int, int], seed: int = 9) -> np.ndarray:
    x1, y1, x2, y2 = box
    shirt = np.random.default_rng(seed).integers(
        0, 255, size=((y2 - y1) // 10, (x2 - x1) // 10, 3), dtype=np.uint8
    )
    picture = picture.copy()
    picture[y1:y2, x1:x2] = cv2.resize(shirt, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return picture


@pytest.mark.parametrize(
    "x, y, zoom, turn", [(0, 0, 1, 0), (45, 0, 1, 0), (-30, 12, 1, 0), (10, 5, 1.04, 0), (8, -6, 0.97, 0.02)]
)
def test_it_measures_a_slide_a_zoom_and_a_turn(x, y, zoom, turn):
    world, watcher = scenery(), CameraWatcher()
    assert watcher.look(view(world, 300, 200), []) is None  # nothing to compare the first look with
    move = watcher.look(view(world, 300 + x, 200 + y, zoom, turn), [])
    for spot in ((100, 100), (640, 360), (1200, 650)):
        in_world = np.array(spot) + (300, 200) - (300 + x, 200 + y)
        how = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) * zoom
        assert move.point(*spot) == pytest.approx(tuple(how @ in_world), abs=1.0)


def test_running_people_dont_count_as_background():
    """Six big players run right, the camera stands still. Counting them would give a wrong answer."""
    world, watcher = view(scenery(), 300, 200), CameraWatcher()
    before = [(100 + 190 * i, 60, 260 + 190 * i, 660) for i in range(6)]
    after = [(x1 + 25, y1, x2 + 25, y2) for x1, y1, x2, y2 in before]
    for boxes in (before, after):
        picture = world
        for n, box in enumerate(boxes):
            picture = with_person(picture, box, seed=n)
        move = watcher.look(picture, boxes)
    assert move.point(640, 360) == pytest.approx((640, 360), abs=0.5)


def test_it_says_when_it_doesnt_know():
    watcher = CameraWatcher()
    watcher.look(view(scenery(1), 300, 200), [])
    assert watcher.look(view(scenery(2), 300, 200), []) is None  # a cut to another place
    flat = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
    assert watcher.look(flat, []) is None and watcher.look(flat, []) is None  # nothing to hold on to


def test_a_box_moves_and_grows_with_the_picture():
    zoom_in = CameraMove(1.1, 0.0, -50.0, 20.0)
    assert zoom_in.box((100, 100, 200, 300)) == pytest.approx((60, 130, 170, 350))
    assert CameraMove.from_saved(zoom_in.to_save()) == zoom_in
    assert CameraMove.from_saved(None) is None


def test_the_camera_is_saved_with_the_film(tmp_path):
    """The camera moves 4 px a picture and we look at every 3rd one, so 12 px a look."""
    world = scenery()[:400, :1100]

    def pan(frame, index, t):
        frame[:] = world[20 : 20 + frame.shape[0], 4 * index : 4 * index + frame.shape[1]]

    film = make_test_video(tmp_path / "pan.mp4", seconds=2, fps=30, draw=pan)
    looks = to_sampled_frames(run_detection_pass(film, detector=lambda frame: ([], [])))
    assert looks[0].camera is None and len(looks) == 20
    for look in looks[1:]:
        assert look.camera.point(160, 90) == pytest.approx((148, 90), abs=0.5)


# --- What it is for ---


def test_a_swinging_camera_doesnt_change_anybodys_id():
    """The camera swings 90 px between two looks. Players are 60 px wide, so no box overlaps its old one."""
    places = [(300, 200, 360, 380), (500, 210, 560, 390), (800, 190, 860, 370)]
    moves = [None, *[CameraMove(1.0, 0.0, 90.0 * side, 0.0) for side in (1, -1, 1, -1, -1)]]

    def ids(with_camera: bool) -> set[tuple[int, ...]]:
        tracker, slid, seen = ByteTracker(10), 0.0, set()
        for move in moves:
            slid += move.dx if move else 0.0
            boxes = [(x1 + slid, y1, x2 + slid, y2) for x1, y1, x2, y2 in places]
            seen.add(tuple(tracker.update(boxes, [0.9] * 3, [RED] * 3, move if with_camera else None)))
        return seen

    assert len(ids(with_camera=True)) == 1
    assert len(ids(with_camera=False)) > 1  # (otherwise this test shows nothing)


def looks(camera_dx: float | None, runs: float, count: int = 21) -> tuple[list, list]:
    """One player alone in the picture, 10 looks a second. `runs`: pixels a look that they really move."""
    frames, points, x = [], [], 200.0
    for i in range(count):
        if i:
            x += runs + (camera_dx or 0.0)
        box, move = (x, 100.0, x + 40, 200.0), CameraMove(1.0, 0.0, camera_dx, 0.0) if camera_dx else None
        frames.append(SampledFrame(i / 10, [Person(box, 0.9, 1, RED)], [], move if i else None))
        points.append(TrackPoint(i / 10, box, 0.9, 1, "tracker" if i else "anchor"))
    return points, frames


def test_a_pan_with_nobody_else_in_the_picture_is_not_a_burst_of_speed():
    points, frames = looks(camera_dx=20.0, runs=0.0)
    assert raw_speeds(points, frames, 2.0) == pytest.approx([0.0, 0.0], abs=0.01)
    points, frames = looks(camera_dx=20.0, runs=30.0)  # 30 px a look = 3 body heights a second
    assert raw_speeds(points, frames, 2.0) == pytest.approx([3.0, 3.0], abs=0.01)


def test_without_a_measured_camera_the_other_players_still_count():
    """Films read by an older version have no camera in their file."""
    points, frames = looks(camera_dx=None, runs=20.0)
    for i, frame in enumerate(frames):  # three others slide along: that's a pan, not a run
        frame.people += [
            Person((x + 20.0 * i, 100, x + 40 + 20.0 * i, 200), 0.9, x, RED) for x in (500, 600, 700)
        ]
    assert raw_speeds(points, frames, 2.0) == pytest.approx([0.0, 0.0], abs=0.01)
    assert center(points[-1].box)[0] > 500
