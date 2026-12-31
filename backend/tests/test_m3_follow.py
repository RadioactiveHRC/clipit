"""Milestone 3: tests for follow(), which turns saved detections plus anchors into a whole-game track.

Written from the design spec alone (not from the code). Each test builds a tiny fake game, one
sampled frame every 0.1 s, and checks which box the tracker says is "you" in every frame.
"""

import copy

import pytest

from clipit.tracking import (
    MAX_LOST_SECONDS,
    Anchor,
    Person,
    SampledFrame,
    TrackPoint,
    follow,
    summarize,
)
from tests.tracking_fakes import (
    BLUE,
    GREEN,
    MOSTLY_RED,
    RED,
    RED_AND_WHITE,
    SAMPLE_FPS,
    W,
    box_at,
    centered_box,
    close_box,
    jersey,
    make_frames,
    player,
)

SOURCES = {"anchor", "tracker", "reacquired", "lost"}


# --- The fake game: our red player A, plus a few other people ---


def walker(i: int, track_id: int = 1) -> Person:
    """Our red player "A" in frame i, walking right at 3 px per frame."""
    return player(box_at(100 + 3 * i), track_id, RED)


FAR_BOX = box_at(500)  # about 9 box-widths away from A


def opponent(track_id: int = 2) -> Person:
    """A blue opponent who stands still, far from A."""
    return player(FAR_BOX, track_id, BLUE)


def two_players(i: int) -> list[Person]:
    """Red A (id 1) walking, and a green player C (id 2) standing still at x=300."""
    return [walker(i), player(box_at(300), 2, GREEN)]


def hide_and_return(i: int) -> list[Person]:
    """A is hidden (say, behind a referee) in frames 10-14, then comes back with a NEW id 5."""
    if 10 <= i < 15:
        return [opponent()]
    return [opponent(), walker(i, 1 if i < 10 else 5)]


START = [Anchor(t=0.0, box=walker(0).box)]  # "That's me": the user picked A in the first frame


def check_track_shape(points: list[TrackPoint], frames: list[SampledFrame]) -> None:
    """Rules every follow() result must obey, whatever the game looks like."""
    assert len(points) == len(frames)  # exactly one point per sampled frame...
    assert [p.t for p in points] == pytest.approx([f.t for f in frames])  # ...in the same order
    for p in points:
        assert p.source in SOURCES
        assert (p.box is None) == (p.source == "lost")  # "lost" means no box, and only lost has no box
        if p.source == "lost":
            assert p.track_id is None
        assert 0.0 <= p.conf <= 1.0


# --- follow: the whole-game track, one point per sampled frame ---


def test_follow_stays_on_the_anchored_track_id():
    frames = make_frames(20, lambda i: [opponent(), walker(i)])
    points = follow(frames, START)
    check_track_shape(points, frames)
    assert points[0].source == "anchor" and points[0].track_id == 1
    for i, p in enumerate(points):
        assert close_box(p.box, walker(i).box) and p.track_id == 1, f"frame {i} is not on player A"
    assert all(p.source == "tracker" for p in points[1:])


def id_mix_up_frames() -> list[SampledFrame]:
    """From frame 10 ByteTrack mixes up ids: the far blue opponent now carries OUR id 1,
    and our player A gets a brand-new id 3."""
    return make_frames(20, lambda i: [walker(i, 1), opponent(2)] if i < 10 else [walker(i, 3), opponent(1)])


def test_follow_does_not_jump_to_another_player_who_takes_our_id():
    frames = id_mix_up_frames()
    points = follow(frames, START)
    check_track_shape(points, frames)
    for p in points[10:]:
        # A 9-box-width teleport into a different jersey is an id mix-up, not our player.
        assert not close_box(p.box, FAR_BOX, tol=20)


def test_follow_finds_our_player_again_after_an_id_mix_up():
    points = follow(id_mix_up_frames(), START)
    for i in range(15, 20):
        assert close_box(points[i].box, walker(i).box) and points[i].track_id == 3


def test_follow_marks_missing_frames_lost_then_reacquires_nearby_same_jersey():
    frames = make_frames(25, hide_and_return)
    points = follow(frames, START)
    check_track_shape(points, frames)
    assert all(p.source == "lost" and p.box is None for p in points[10:15])
    assert points[15].source == "reacquired"
    for i in range(15, 25):
        assert close_box(points[i].box, walker(i).box) and points[i].track_id == 5
        assert points[i].source in {"tracker", "reacquired"}
    summary = summarize(points)
    assert summary["reacquisitions"] == 1
    assert len(summary["lost_segments"]) == 1 and summary["lost_segments"][0][0] == pytest.approx(1.0)


def test_follow_does_not_reacquire_someone_in_a_different_jersey():
    # A leaves at frame 10, and a blue player (new id 7) shows up exactly where A would be.
    frames = make_frames(20, lambda i: [walker(i)] if i < 10 else [player(walker(i).box, 7, BLUE)])
    points = follow(frames, START)
    check_track_shape(points, frames)
    assert all(p.source == "lost" for p in points[10:])


def test_follow_keeps_looking_after_a_long_loss():
    # A is gone for longer than MAX_LOST_SECONDS (say a camera cut), then comes back half a
    # box-width from where they vanished, with new id 8. The tracker must still be searching.
    back = 10 + round((MAX_LOST_SECONDS + 1.0) * SAMPLE_FPS)
    returned = box_at(100 + W / 2)

    def people(i):
        if i < 10:
            return [opponent(), player(box_at(100), 1, RED)]
        return [opponent()] if i < back else [opponent(), player(returned, 8, RED)]

    frames = make_frames(back + 10, people)
    points = follow(frames, START)
    check_track_shape(points, frames)
    assert all(p.source == "lost" for p in points[10:back])
    assert any(p.source == "reacquired" for p in points[back : back + 3])
    assert close_box(points[-1].box, returned) and points[-1].track_id == 8


def test_follow_never_follows_the_ball():
    # After A leaves, only a ball is near A's spot. Balls are saved for Milestone 4, not tracked.
    ball = Person(box=(110.0, 130.0, 130.0, 150.0), conf=0.6, track_id=None, hist=None)
    frames = [
        SampledFrame(t=i / SAMPLE_FPS, people=[walker(i)] if i < 10 else [], balls=[ball]) for i in range(20)
    ]
    points = follow(frames, START)
    check_track_shape(points, frames)
    assert all(p.source == "lost" for p in points[10:])


def test_follow_later_anchor_wins_from_its_time_on():
    frames = make_frames(20, two_players)
    only_first = follow(frames, START)
    # At t=1.0 the user says "no, THAT's me" and clicks on green player C.
    points = follow(frames, START + [Anchor(t=1.0, box=box_at(300))])
    check_track_shape(points, frames)
    assert points[10].source == "anchor" and points[10].track_id == 2
    for i in range(10, 20):
        assert close_box(points[i].box, box_at(300)) and points[i].track_id == 2
    assert all(p.source == "tracker" for p in points[11:])
    # Before the new anchor, nothing changed.
    for before, after in zip(only_first[:10], points[:10], strict=True):
        assert (after.box, after.track_id, after.source) == (before.box, before.track_id, before.source)


def test_follow_fills_frames_before_the_first_anchor_by_going_backward():
    frames = make_frames(20, lambda i: [opponent(), walker(i)])
    points = follow(frames, [Anchor(t=1.0, box=walker(10).box)])
    check_track_shape(points, frames)
    assert points[10].source == "anchor"
    for i in range(10):
        assert close_box(points[i].box, walker(i).box) and points[i].track_id == 1
        assert points[i].source == "tracker"


def test_follow_going_backward_can_also_reacquire():
    # Early in the game ByteTrack called A "9"; from frame 5 on it calls A "1". The user picked
    # A at t=1.5, so the tracker walks backward and must switch to id 9 to cover frames 0-4.
    frames = make_frames(20, lambda i: [opponent(), walker(i, 9 if i < 5 else 1)])
    points = follow(frames, [Anchor(t=1.5, box=walker(15).box)])
    check_track_shape(points, frames)
    for i in [*range(3), *range(5, 20)]:
        assert close_box(points[i].box, walker(i).box), f"frame {i} is not on player A"
    assert all(p.track_id == 9 for p in points[:3])
    assert any(p.source == "reacquired" for p in points[:5])


@pytest.mark.parametrize("anchor_t", [0.47, 0.53])
def test_follow_snaps_an_anchor_to_the_nearest_sampled_frame(anchor_t):
    frames = make_frames(10, lambda i: [walker(i)])
    points = follow(frames, [Anchor(t=anchor_t, box=walker(5).box)])
    check_track_shape(points, frames)
    assert [p.source for p in points].count("anchor") == 1
    assert points[5].source == "anchor" and points[5].track_id == 1


@pytest.mark.parametrize("anchor_x, expected_id", [(105, 1), (120, 2)])
def test_follow_anchor_matches_the_detection_it_overlaps_most(anchor_x, expected_id):
    # Two overlapping players: red id 1 at x=100 and green id 2 at x=125. The clicked box
    # overlaps one by IoU 0.78 and the other by 0.33; the bigger overlap wins.
    frames = make_frames(10, lambda i: [player(box_at(100), 1, RED), player(box_at(125), 2, GREEN)])
    points = follow(frames, [Anchor(t=0.0, box=box_at(anchor_x))])
    check_track_shape(points, frames)
    assert points[0].source == "anchor"
    assert all(p.track_id == expected_id for p in points)


def test_follow_anchor_that_matches_nobody_is_kept_and_reacquired_from():
    # In frame 0 YOLO missed our player (only the far opponent was found), so the clicked box
    # matches no detection. It still counts as a manual point, and from frame 1 a red player
    # (id 3) is right next to it. With no jersey color saved yet, position has to do the work.
    frames = make_frames(10, lambda i: [opponent()] if i == 0 else [opponent(), player(box_at(104), 3, RED)])
    points = follow(frames, START)
    check_track_shape(points, frames)
    assert points[0].source == "anchor" and close_box(points[0].box, box_at(100))
    assert points[0].track_id is None
    assert any(p.source == "reacquired" for p in points[1:4])
    assert close_box(points[-1].box, box_at(104)) and points[-1].track_id == 3


def test_follow_anchor_order_in_the_list_does_not_matter():
    # The user can fix the track at a time BEFORE their original pick, so anchors may arrive unsorted.
    frames = make_frames(20, two_players)
    anchors = [Anchor(t=1.0, box=box_at(300)), Anchor(t=0.0, box=walker(0).box)]
    assert follow(frames, anchors) == follow(frames, sorted(anchors, key=lambda a: a.t))


def test_follow_with_no_frames_returns_an_empty_track():
    assert follow([], []) == []
    assert follow([], START) == []


def test_follow_without_anchors_marks_everything_lost():
    frames = make_frames(10, lambda i: [walker(i), opponent()])
    points = follow(frames, [])
    check_track_shape(points, frames)
    assert all(p.source == "lost" for p in points)


def test_follow_is_repeatable_and_does_not_change_its_inputs():
    # follow() re-runs on the same saved detections every time an anchor changes, so it must not
    # edit them (for example by blending colors into a Person's hist in place). A's shirt flickers
    # between red and mostly-red (stadium lights), so any in-place color blending would show up.
    def people(i):
        shirt = RED if i % 2 else MOSTLY_RED
        return [player(p.box, p.track_id, shirt) if p.hist == RED else p for p in hide_and_return(i)]

    frames, anchors = make_frames(25, people), list(START)
    frames_before, anchors_before = copy.deepcopy(frames), copy.deepcopy(anchors)
    first = follow(frames, anchors)
    assert frames == frames_before and anchors == anchors_before
    assert follow(frames, anchors) == first


# --- Hard cases found by running real YOLO on a test game (integration review) ---

EDGE = 1280.0  # the right edge of the picture
BIG_W, BIG_H = 70.0, 175.0  # a 720p-sized player


def clipped(x1: float, y1: float) -> tuple[float, float, float, float]:
    """A big player's box, cut off by the right edge of the picture like YOLO's would be."""
    return (x1, y1, min(x1 + BIG_W, EDGE), y1 + BIG_H)


def test_follow_finds_a_player_who_runs_out_of_the_picture_and_back_in():
    # Frames 0-16: red A runs right and out of the picture; their box shrinks to a 20 px sliver.
    # Frames 17-39: gone. From frame 40: they come back in 120 px lower (they ran along the
    # sideline), with a new tracker id. The search must be sized for a WHOLE person, not the sliver.
    def people(i):
        crowd = [player(box_at(300, 300, BIG_W, BIG_H), 9, BLUE)]
        if i <= 16:
            return crowd + [player(clipped(1100 + 10 * i, 300), 1, RED)]
        if i >= 40:
            return crowd + [player(clipped(1265 - 10 * (i - 40), 420), 2, RED)]
        return crowd

    frames = make_frames(60, people)
    points = follow(frames, [Anchor(t=0.0, box=clipped(1100, 300))])
    check_track_shape(points, frames)
    assert all(p.source == "lost" for p in points[17:40])
    assert any(p.source == "reacquired" for p in points[40:43])  # found again within 0.3 s
    for i in range(43, 60):
        assert close_box(points[i].box, clipped(1265 - 10 * (i - 40), 420)) and points[i].track_id == 2


def test_follow_finds_the_whole_player_after_following_a_small_visible_piece():
    # A blue player stands in front of red A (frames 8-19). For a while YOLO only sees A's
    # shoulders (a small 30x30 box) and the tracker keeps A's id on that piece. Then A is fully
    # hidden, and comes back full size with a new id. The small piece must not become "A's size".
    def people(i):
        if i < 8:
            return [player(box_at(100), 1, RED), player(box_at(200), 9, BLUE)]
        if i < 20:
            front = player(box_at(105), 9, BLUE)
            if i < 14:
                return [front, Person(box=(105.0, 100.0, 135.0, 130.0), conf=0.4, track_id=1, hist=list(RED))]
            return [front]
        return [player(box_at(105), 9, BLUE), player(box_at(150), 4, RED)]

    frames = make_frames(30, people)
    points = follow(frames, START)
    check_track_shape(points, frames)
    assert points[20].source == "reacquired"
    for i in range(20, 30):
        assert close_box(points[i].box, box_at(150)) and points[i].track_id == 4


WHITE = jersey({12: 1.0})
RED_IN_SHADE = jersey({0: 0.75, 1: 0.25})  # A's red shirt under different light: 0.75 like RED


def test_follow_keeps_the_jersey_when_the_tracker_swaps_ids_at_a_crossing():
    # Red-and-white A runs right, an all-white opponent runs left. They meet at frame 10 and the
    # tracker swaps their ids. White is a half match for red-and-white (0.5), so only the much
    # better match standing right there tells us the ids were swapped.
    def people(i):
        a, b = box_at(100 + 3 * i), box_at(160 - 3 * i)
        ids = (1, 2) if i < 10 else (3, 1)
        return [player(a, ids[0], RED_AND_WHITE), player(b, ids[1], WHITE)]

    frames = make_frames(30, people)
    points = follow(frames, [Anchor(t=0.0, box=box_at(100))])
    check_track_shape(points, frames)
    for i, p in enumerate(points):
        assert close_box(p.box, box_at(100 + 3 * i)), f"frame {i} is not on player A"


def test_follow_finds_the_player_again_after_taking_a_neighbours_id():
    # Red A (id 1) stands next to blue B (id 2). At frame 10 the tracker swaps their ids, and A's
    # shirt now reads a bit differently (0.75). B was A's neighbour, so A's new id 2 is suspicious
    # at first, but that suspicion must wear off: A is found again within about a second.
    def people(i):
        a, b = box_at(100 + 3 * i), box_at(160)
        if i < 10:
            return [player(a, 1, RED), player(b, 2, BLUE)]
        return [player(a, 2, RED_IN_SHADE), player(b, 1, BLUE)]

    frames = make_frames(100, people)
    points = follow(frames, START)
    check_track_shape(points, frames)
    found_again = next(i for i in range(10, 100) if points[i].box is not None)
    assert found_again <= 22  # 1.2 s
    assert all(close_box(p.box, walker(i).box) for i, p in enumerate(points) if i >= found_again)


@pytest.mark.parametrize("anchor_frame", [0, 29])  # walking forward, and backward from a late pick
def test_follow_treats_a_short_yolo_miss_with_the_same_id_as_a_blink(anchor_frame):
    # YOLO misses A in frame 10 and in frames 20-21, but the tracker keeps A's id 1. That is not
    # "lost, then found again": the gap is filled in, and the summary stays clean.
    missed = {10, 20, 21}
    frames = make_frames(30, lambda i: [opponent()] + ([] if i in missed else [walker(i)]))
    points = follow(frames, [Anchor(t=anchor_frame / SAMPLE_FPS, box=walker(anchor_frame).box)])
    check_track_shape(points, frames)
    assert {p.source for p in points} == {"anchor", "tracker"}
    for i in missed:
        assert close_box(points[i].box, walker(i).box) and points[i].track_id == 1
    summary = summarize(points)
    assert summary["coverage"] == 1.0 and summary["reacquisitions"] == 0 and summary["lost_segments"] == []


def test_follow_a_longer_miss_is_still_lost_even_with_the_same_id():
    frames = make_frames(30, lambda i: [opponent()] + ([] if 10 <= i < 16 else [walker(i)]))
    points = follow(frames, START)
    assert all(p.source == "lost" for p in points[10:16])
    assert points[16].source == "reacquired" and summarize(points)["reacquisitions"] == 1


def test_follow_lets_go_when_the_id_slides_onto_a_referee():
    # From a real game: A walks past a referee, and A's id stays on the referee. Some of the referee's
    # picture looks like A's (0.45: the wall behind them), so the box sat there for 10 seconds.
    referee = jersey({0: 0.45, 12: 0.55})

    def people(i):
        return [player(box_at(100 + 5 * i), 1, RED)] if i < 10 else [player(box_at(150), 1, referee)]

    points = follow(make_frames(60, people), START)
    assert all(p.box is not None for p in points[:10])
    assert all(p.box is None for p in points[10:])  # a gap, not a box on somebody else


def test_follow_keeps_a_player_who_starts_to_sprint():
    # From the demo game: standing, the box is thin and its middle is all jersey. In a sprint the legs spread,
    # the box gets three times wider, and most of its middle is grass (0.45). It is still the same player.
    mostly_grass = jersey({0: 0.45, 4: 0.55})

    def people(i):
        if i < 10:
            return [player(centered_box(100, 150), 1, RED)]
        return [player(centered_box(100 + 8 * (i - 10), 150, w=3 * W), 1, mostly_grass)]

    points = follow(make_frames(40, people), [Anchor(t=0.0, box=centered_box(100, 150))])
    assert all(p.source in ("anchor", "tracker") for p in points)


def test_follow_ignores_a_second_box_on_the_same_sprinter():
    # Also from the demo game: for two frames YOLO boxed the sprinter twice, a thin box inside the wide one.
    # The thin one looked more like them, so we hopped to it, and then took the wide one for somebody else.
    mostly_grass = jersey({0: 0.45, 4: 0.55})
    teammate = player(box_at(900), 5, RED)

    def people(i):
        if i < 10:
            return [player(centered_box(100, 150), 1, RED), teammate]
        x = 100 + 8 * (i - 10)
        thin = [player(centered_box(x, 150), 9, RED)] if i in (20, 21) else []
        return [player(centered_box(x, 150, w=3 * W), 1, mostly_grass), teammate, *thin]

    points = follow(make_frames(40, people), [Anchor(t=0.0, box=centered_box(100, 150))])
    assert all(p.track_id == 1 for p in points)
