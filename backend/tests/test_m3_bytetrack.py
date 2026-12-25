"""The tracker's ids: one person keeps one id, and an id never moves to somebody in another jersey.

The last tests come from real game film, where about half of the players are "unsure" detections (small,
blurred or half hidden). Our drawn test games never had that.
"""

from clipit.bytetrack import ByteTracker
from tests.tracking_fakes import BLUE, RED, SAMPLE_FPS, box_at, jersey

SURE, UNSURE = 0.9, 0.3
NO_COLORS = jersey({})  # a box too small to read a jersey from


def ids_over_time(looks: list[list[tuple]]) -> list[list[int]]:
    """Run the tracker on a list of looks. Each look lists the people in it as (box, conf, jersey)."""
    tracker = ByteTracker(SAMPLE_FPS)
    return [
        tracker.update([box for box, _, _ in look], [conf for _, conf, _ in look], [c for _, _, c in look])
        for look in looks
    ]


def test_a_walking_person_keeps_their_id():
    ids = ids_over_time([[(box_at(100 + 5 * i), SURE, RED)] for i in range(20)])
    assert ids == [[1]] * 20


def test_an_id_survives_a_moment_unseen_but_not_a_long_one():
    def looks(missed):
        return [[(box_at(100), SURE, RED)], *[[]] * missed, [(box_at(100), SURE, RED)]]

    assert ids_over_time(looks(missed=5))[-1] == [1]
    assert ids_over_time(looks(missed=15))[-1] == [2]


def test_an_id_never_moves_to_somebody_in_another_jersey():
    # Red runs out of view exactly where blue stands: blue's box overlaps the place red should be.
    ids = ids_over_time([[(box_at(100), SURE, RED)], [(box_at(105), SURE, BLUE)], [(box_at(100), SURE, RED)]])
    assert ids == [[1], [2], [1]]


def test_without_readable_colors_the_overlap_decides():
    looks = [[(box_at(100), SURE, RED)], [(box_at(102), SURE, NO_COLORS)], [(box_at(104), SURE, RED)]]
    ids = ids_over_time(looks)
    assert ids == [[1], [1], [1]]


def test_an_unsure_look_right_after_a_missed_one_keeps_the_id():
    # Seen, missed for a moment, then seen again but blurry. That is still the same person.
    looks = [[(box_at(100), SURE, RED)], [], [], [(box_at(103), UNSURE, RED)], [(box_at(104), SURE, RED)]]
    assert [ids for ids in ids_over_time(looks) if ids] == [[1], [1], [1]]


def test_an_unsure_look_long_after_is_somebody_new():
    ids = ids_over_time([[(box_at(100), SURE, RED)], *[[]] * 6, [(box_at(100), UNSURE, RED)]])
    assert ids[-1] == [2]
