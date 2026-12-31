"""Milestone 3, stage B: follow ONE player through the whole game, using detections saved earlier.

This file is pure logic: no files, no video, no YOLO. It gets a list of sampled frames (who was
where, with which tracker id and jersey colors) plus the moments the athlete confirmed "that's me"
(anchors), and decides where the athlete is in every frame. Because it never touches the video, it
re-runs in well under a second whenever the athlete fixes the track.

How following works, in plain words:
1. Start at an anchor and remember the athlete's tracker id, jersey colors and usual size.
2. Each next frame, stay with the same tracker id while it exists, is close by and still looks like
   them. If YOLO misses them for a moment but the id comes back, that was just a blink.
3. If the id disappears (hidden behind someone, out of the picture, a camera cut), the athlete is
   LOST. Every frame we look around where we last saw them for someone with the same jersey colors,
   in a circle that grows the longer they are gone. Finding them is a "re-acquisition".
4. Teammates wear the same jersey, so once we have seen a LOOKALIKE next to the athlete, colors can't
   prove who somebody is. Then we only believe a match right where the athlete should be, right after
   losing them, and only if it can't be one of the teammates (lookalikes.py). Otherwise they stay lost:
   a gap the athlete can see and fix beats a wrong player.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

# Box helpers and jersey colors live in their own small files. torso_histogram isn't used here, but
# importing it lets everything about tracking one player be found in this one module.
from .camera import CameraMove
from .geometry import Box, blend, center, iou, nearest_frame_index
from .jersey import MIN_COLOR_SIMILARITY, color_similarity
from .jersey import torso_histogram as torso_histogram
from .lookalikes import Lookalikes
from .track_repair import repair_before_fix


@dataclass
class Person:
    box: Box
    conf: float
    track_id: int | None  # the tracker's id for this person (None if the tracker gave none)
    hist: list[float] | None  # jersey colors, see jersey.torso_histogram()


@dataclass
class SampledFrame:
    t: float
    people: list[Person]
    balls: list[Person]  # balls use track_id=None, hist=None
    camera: CameraMove | None = None  # how the camera moved since the frame before (None = not known)


@dataclass
class Anchor:
    t: float
    box: Box


@dataclass
class TrackPoint:
    t: float
    box: Box | None  # None when the athlete is lost in this frame
    conf: float
    track_id: int | None
    source: str  # "anchor" | "tracker" | "reacquired" | "lost"


# --- Following and re-acquisition (all distances are measured in box widths) ---

ANCHOR_MIN_IOU = 0.3  # an anchor must overlap a detection this much to "snap" to it
SEARCH_RADIUS_BOX_WIDTHS = 1.5  # right after losing the athlete, look this far from where they were
RADIUS_GROWTH_PER_SECOND = 1.0  # ...and widen the circle by this much for every second they stay lost
MAX_SEARCH_RADIUS_BOX_WIDTHS = 15.0  # the circle stops growing here
MAX_LOST_SECONDS = 3.0  # after this long, demand a much closer jersey match (STRICT_...)
STRICT_COLOR_SIMILARITY = 0.8  # far away and long gone: only a near-identical jersey will do
MIN_SIZE_RATIO, MAX_SIZE_RATIO = 0.5, 2.0  # a candidate's height vs the athlete's usual height...
SIZE_SLACK_PER_SECOND = 0.25  # ...and those limits loosen 25% per second lost (they may run toward us)
MAX_SIZE_SLACK = 1.5  # ...up to 1.5x looser (0.33x to 3x)
MIN_WIDTH_TO_HEIGHT = 0.4  # a whole person is about this wide for their height; thinner = cut off
COLOR_WEIGHT = 0.7  # the best candidate is 70% "same colors" + 30% "close to where they were"
# Trackers sometimes swap ids; a very different jersey means a swap. At 0.4 the box could slide from a player
# onto a referee and stay there. Measured with the gaps filled, 0.5 put it on somebody else less often:
# 10% -> 7% in a whole basketball game, 10% -> 8% in 24 copies of another one, 3% -> 2% in ice hockey.
SAME_TRACK_MIN_SIMILARITY = 0.5
# But in a sprint the legs spread, the box gets wide and its middle is mostly grass: same player, other
# colors. So a box this much wider than usual for its height may look less like them. The drawn demo game
# needs this. On the same real films, "box on somebody else" moved by 0.2 points or less on average.
WIDE_BOX = 1.6
WIDE_BOX_MIN_SIMILARITY = 0.35
SWAP_MARGIN = 0.2  # a so-so jersey means a swap too, when someone nearby matches this much better
CONFIDENT_CONF = 0.5  # only learn from frames where YOLO is at least this sure...
CONFIDENT_SIMILARITY = 0.7  # ...the jersey clearly matches...
CONFIDENT_MAX_OVERLAP = 0.1  # ...and nobody else's box overlaps (their colors would mix in)
HIST_LEARNING_RATE = 0.1  # how fast the remembered jersey colors adapt (slow on purpose)
SIZE_LEARNING_RATE = 0.3  # how fast the remembered size adapts (a bit faster: people run at the camera)
# With lookalikes around, a match must be this close to where the athlete should be, this soon, and pass the
# elimination in lookalikes.py. Measured on a real basketball and a real soccer game, each made 24 times with
# other small bumps, gaps filled by a careful user: the box was on somebody else 16% -> 6% of the time in
# basketball (soccer 3% -> 2%) and on the athlete 45% -> 51% (47% -> 50%), together with camera.py. (An older
# count, without the moments when YOLO missed the athlete. With them, the 6% was 10%.)
LOOKALIKE_REACH_BOX_WIDTHS = 1.0
LOOKALIKE_LOST_SECONDS = 1.0
MAX_PROJECT_SECONDS = 1.0  # when lost, guess they kept running for at most this long
BLINK_SECONDS = 0.4  # the same tracker id back within this time: YOLO blinked, the athlete wasn't lost


def search_radius(box_width: float, seconds_lost: float) -> float:
    """How far (in pixels) to look for a lost athlete: a circle that grows the longer they are gone."""
    widths = SEARCH_RADIUS_BOX_WIDTHS + RADIUS_GROWTH_PER_SECOND * max(0.0, seconds_lost)
    return min(widths, MAX_SEARCH_RADIUS_BOX_WIDTHS) * box_width


def reacquire(
    last_box: Box,
    last_hist: list[float] | None,
    candidates: list[Person],
    seconds_lost: float,
    exclude_track_ids: set[int] | None = None,
) -> Person | None:
    """Pick the person most likely to be the lost athlete, or None if nobody fits.

    A candidate must be inside the search circle around last_box's center, about the same height
    (0.5x to 2x, a bit looser the longer they are gone), and wear a similar jersey. Among those we
    pick the best mix of "same colors" and "close by". After MAX_LOST_SECONDS the jersey must match
    much more closely, because the circle is big by then and a wrong person is more likely inside it.

    Without remembered colors (last_hist is None, e.g. a hand-drawn anchor) we can only go by
    position, so the closest person inside the circle wins.
    """
    height = max(last_box[3] - last_box[1], 1.0)
    # A box much thinner than a person was cut off (by the edge of the picture, or someone in
    # front). Size the circle for a whole person, or it would be tiny and miss them coming back.
    width = max(last_box[2] - last_box[0], MIN_WIDTH_TO_HEIGHT * height, 1.0)
    radius = search_radius(width, seconds_lost)
    min_similarity = MIN_COLOR_SIMILARITY if seconds_lost <= MAX_LOST_SECONDS else STRICT_COLOR_SIMILARITY
    slack = min(1.0 + SIZE_SLACK_PER_SECOND * max(0.0, seconds_lost), MAX_SIZE_SLACK)
    cx, cy = center(last_box)
    best, best_score = None, -1.0
    for person in candidates:
        if exclude_track_ids and person.track_id in exclude_track_ids:
            continue
        px, py = center(person.box)
        distance = math.hypot(px - cx, py - cy)
        if distance > radius:
            continue
        size_ratio = (person.box[3] - person.box[1]) / height
        if not MIN_SIZE_RATIO / slack <= size_ratio <= MAX_SIZE_RATIO * slack:
            continue
        closeness = 1.0 - distance / radius
        if last_hist is None:
            score = closeness
        else:
            similarity = color_similarity(last_hist, person.hist)
            if similarity < min_similarity:
                continue
            score = COLOR_WEIGHT * similarity + (1 - COLOR_WEIGHT) * closeness
        if score > best_score:
            best, best_score = person, score
    return best


# --- Following ---


@dataclass
class _Follower:
    """What we remember about the athlete while walking through the frames."""

    box: Box  # where we last saw them
    hist: list[float] | None  # their jersey colors (slowly updated)
    track_id: int | None
    last_seen_t: float
    size: tuple[float, float]  # their usual width and height, learned only from clear views
    lost: bool = False
    whole_view: bool = True  # was the last box a whole person (not cut off or half hidden)?
    velocity: tuple[float, float] = (0.0, 0.0)  # pixels per second, in the direction we walk
    lookalikes: Lookalikes = field(default_factory=Lookalikes)  # who else wears their colors


def _size(box: Box) -> tuple[float, float]:
    return box[2] - box[0], box[3] - box[1]


def _usual_width(follower: _Follower) -> float:
    width, height = follower.size
    return max(width, MIN_WIDTH_TO_HEIGHT * height, 1.0)


def _lost_point(frame: SampledFrame) -> TrackPoint:
    return TrackPoint(frame.t, None, 0.0, None, "lost")


def _start_at(frame: SampledFrame, anchor: Anchor) -> tuple[TrackPoint, _Follower]:
    """Snap an anchor to the detection it overlaps most; if none overlaps enough, trust the box."""
    best = max(frame.people, key=lambda p: iou(p.box, anchor.box), default=None)
    if best is not None and iou(best.box, anchor.box) >= ANCHOR_MIN_IOU:
        follower = _Follower(best.box, best.hist, best.track_id, frame.t, _size(best.box))
        follower.lookalikes.note(frame, best, best.hist)
        return TrackPoint(frame.t, best.box, best.conf, best.track_id, "anchor"), follower
    # A "manual point": nobody was detected there, so we start from the athlete's own box.
    follower = _Follower(anchor.box, None, None, frame.t, _size(anchor.box))
    return TrackPoint(frame.t, anchor.box, 1.0, None, "anchor"), follower


def _search_box(follower: _Follower, seconds_lost: float) -> Box:
    """Where to look for the athlete: a box of their usual size, where they were probably heading."""
    cx, cy = center(follower.box)
    if follower.whole_view:
        # Only a whole person moves the way the athlete runs. A box cut off by the edge of the
        # picture shrinks as they leave, so its "speed" would send the guess off screen.
        ahead = min(seconds_lost, MAX_PROJECT_SECONDS)
        cx, cy = cx + follower.velocity[0] * ahead, cy + follower.velocity[1] * ahead
    width, height = _usual_width(follower), follower.size[1]
    return (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)


def _is_wide(follower: _Follower, box: Box) -> bool:
    """Did the athlete's box get much wider than usual? Then they sprint, and its colors are mostly grass."""
    (width, height), (usual_width, usual_height) = _size(box), follower.size
    return width * usual_height >= WIDE_BOX * usual_width * height


def _same_track(follower: _Follower, frame: SampledFrame, seconds: float) -> Person | None:
    """The detection with the athlete's tracker id, unless the tracker gave that id to someone else."""
    if follower.track_id is None:
        return None
    person = next((p for p in frame.people if p.track_id == follower.track_id), None)
    if person is None:
        return None
    reach = search_radius(_usual_width(follower), seconds)
    jumped = math.dist(center(person.box), center(follower.box)) > reach
    enough = WIDE_BOX_MIN_SIMILARITY if _is_wide(follower, person.box) else SAME_TRACK_MIN_SIMILARITY
    different = bool(follower.hist and person.hist) and color_similarity(follower.hist, person.hist) < enough
    if jumped or different:
        follower.track_id = None  # that id belongs to someone else now: stop trusting it
        return None
    return person


def _better_jersey_nearby(
    follower: _Follower, frame: SampledFrame, person: Person, seconds: float
) -> Person | None:
    """Someone close by whose jersey matches MUCH better than the person carrying the athlete's id.

    When two players cross, the tracker can swap their ids. If the id now sits on a so-so match
    while a clearly better match stands right there, we follow the jersey instead of the id.
    """
    if follower.hist is None or _is_wide(follower, person.box):
        # YOLO sometimes boxes a sprinter twice, a thin box inside the wide one. The thin one shows more
        # jersey, but hopping to it lost number 10 in 3 of 17 slightly changed copies of the demo game.
        return None
    similarity = color_similarity(follower.hist, person.hist)
    if similarity >= MIN_COLOR_SIMILARITY:
        return None  # a good match: trust the tracker
    others = [p for p in frame.people if p is not person]
    teammates = set(follower.lookalikes.teammates)
    better = reacquire(_search_box(follower, seconds), follower.hist, others, seconds, teammates)
    if better is not None and color_similarity(follower.hist, better.hist) >= similarity + SWAP_MARGIN:
        return better
    return None


def _search(follower: _Follower, frame: SampledFrame, seconds_lost: float) -> Person | None:
    """Look for the lost athlete by jersey colors around where they were probably heading."""
    box, people = _search_box(follower, seconds_lost), frame.people
    known = follower.lookalikes
    if known.teammates or follower.hist is None:  # colors can't prove who it is: be strict
        width, spot = _usual_width(follower), center(box)
        if seconds_lost > LOOKALIKE_LOST_SECONDS + 1e-6:
            return None
        if known.one_could_be_at(spot, frame, follower.last_seen_t, width):
            return None
        reach = LOOKALIKE_REACH_BOX_WIDTHS * width
        people = [p for p in people if math.dist(center(p.box), spot) <= reach]
        return reacquire(box, follower.hist, people, seconds_lost, known.with_athlete)
    return reacquire(box, follower.hist, people, seconds_lost)


def _is_confident(follower: _Follower, frame: SampledFrame, person: Person) -> bool:
    """A clear, unblocked view of the athlete: safe to learn their colors and size from."""
    if person.conf < CONFIDENT_CONF or person.hist is None:
        return False
    if follower.hist is not None and color_similarity(follower.hist, person.hist) < CONFIDENT_SIMILARITY:
        return False
    return all(iou(person.box, p.box) < CONFIDENT_MAX_OVERLAP for p in frame.people if p is not person)


def _remember(follower: _Follower, frame: SampledFrame, person: Person) -> None:
    """Update what we know after finding the athlete in this frame."""
    seconds = abs(frame.t - follower.last_seen_t)
    if follower.lost or seconds <= 0:
        follower.velocity = (0.0, 0.0)  # after a gap (or a camera cut) the old speed means nothing
    else:
        (old_x, old_y), (new_x, new_y) = center(follower.box), center(person.box)
        vx, vy = (new_x - old_x) / seconds, (new_y - old_y) / seconds
        follower.velocity = (0.5 * follower.velocity[0] + 0.5 * vx, 0.5 * follower.velocity[1] + 0.5 * vy)
    width, height = _size(person.box)
    # Much thinner or shorter than usual: cut off by the edge of the picture, or half hidden.
    follower.whole_view = width >= 0.6 * _usual_width(follower) and height >= 0.75 * follower.size[1]
    confident = _is_confident(follower, frame, person)
    if follower.hist is None:
        follower.hist = person.hist  # e.g. after a hand-drawn anchor: now we know their colors
    elif confident:
        # Blend in 10% of today's colors, so slow lighting changes are fine but a wrong person
        # can't take over the remembered jersey in a single frame.
        blended = blend(follower.hist, person.hist, HIST_LEARNING_RATE)
        total = sum(blended)
        follower.hist = [x / total for x in blended] if total > 0 else follower.hist
    if confident:
        # The size is learned slowly too, so a few half-hidden frames can't shrink it.
        follower.size = tuple(blend(list(follower.size), [width, height], SIZE_LEARNING_RATE))
    follower.lookalikes.note(frame, person, follower.hist)
    follower.box, follower.track_id = person.box, person.track_id
    follower.last_seen_t, follower.lost = frame.t, False


def _step(follower: _Follower, frame: SampledFrame) -> TrackPoint:
    """Find the athlete in the next frame (forward or backward in time)."""
    seconds = abs(frame.t - follower.last_seen_t)
    person = _same_track(follower, frame, seconds)
    source = "reacquired" if follower.lost else "tracker"
    if person is not None:
        swapped = _better_jersey_nearby(follower, frame, person, seconds)
        if swapped is not None:
            person, source = swapped, "reacquired"
    else:
        person, source = _search(follower, frame, seconds), "reacquired"
    if person is None:
        follower.lost = True
        return _lost_point(frame)
    _remember(follower, frame, person)
    return TrackPoint(frame.t, person.box, person.conf, person.track_id, source)


def _is_blink(before: TrackPoint, after: TrackPoint) -> bool:
    """Seen, missed for a moment, then seen again with the SAME tracker id: YOLO just blinked."""
    same_id = before.track_id is not None and before.track_id == after.track_id
    return same_id and abs(after.t - before.t) <= BLINK_SECONDS + 1e-6


def _between(before: TrackPoint, after: TrackPoint, t: float) -> TrackPoint:
    """A box part-way between two sightings, for a frame where YOLO missed the athlete."""
    share = (t - before.t) / (after.t - before.t)
    box = tuple(a + share * (b - a) for a, b in zip(before.box, after.box, strict=True))
    return TrackPoint(t, box, min(before.conf, after.conf), after.track_id, "tracker")


def _walk(frames: list[SampledFrame], follower: _Follower, points: list, start: int, stop: int, step: int):
    """Follow the athlete from the anchor at frame `start` toward `stop`, one frame at a time."""
    seen = start  # the last frame where we had the athlete
    for i in range(start + step, stop, step):
        point = _step(follower, frames[i])
        if point.box is not None:
            if i != seen + step and _is_blink(points[seen], point):
                for j in range(seen + step, i, step):
                    points[j] = _between(points[seen], point, frames[j].t)
                point = replace(point, source="tracker")  # not "found again": never really lost
            seen = i
        points[i] = point


def follow(frames: list[SampledFrame], anchors: list[Anchor]) -> list[TrackPoint]:
    """Where the athlete is in every sampled frame: one TrackPoint per frame, in the same order.

    Each anchor is followed forward until the next anchor (the later anchor wins from its time on).
    The first anchor is also followed backward, to the start of the video. Every later anchor (a fix)
    is followed backward too, and repair_before_fix() decides how much of the time just before the
    fix that repairs, because people usually tap a little after the box went wrong.
    """
    if not frames:
        return []
    if not anchors:
        return [_lost_point(frame) for frame in frames]
    times = [frame.t for frame in frames]
    starts: dict[int, Anchor] = {}
    for anchor in sorted(anchors, key=lambda a: a.t):
        starts[nearest_frame_index(times, anchor.t)] = anchor  # same frame twice: the later one wins
    order = sorted(starts)
    points: list[TrackPoint | None] = [None] * len(frames)
    for n, index in enumerate(order):
        end = order[n + 1] if n + 1 < len(order) else len(frames)
        points[index], follower = _start_at(frames[index], starts[index])
        _walk(frames, follower, points, index, end, 1)
        if n == 0:
            _, follower = _start_at(frames[index], starts[index])  # fresh memory for the walk back
            _walk(frames, follower, points, index, -1, -1)
        else:
            back: list[TrackPoint | None] = [None] * len(frames)  # who the fix's player was, going back
            back[index], follower = _start_at(frames[index], starts[index])
            _walk(frames, follower, back, index, order[n - 1] - 1, -1)  # down to the previous anchor too
            repair_before_fix(points, back, order[n - 1], index)
    return [point for point in points if point is not None]


def summarize(points: list[TrackPoint]) -> dict:
    """{coverage, reacquisitions, lost_segments} for a followed track.

    coverage: the fraction of frames where we know where the athlete is (0 to 1).
    reacquisitions: how many TIMES we found the athlete again (a run of back-to-back "reacquired"
        frames counts once: that's one search that kept finding them by jersey color).
    lost_segments: [first lost t, last lost t] for each stretch of frames where they were lost.
    """
    segments: list[list[float]] = []
    reacquisitions = 0
    previous = None
    for point in points:
        if point.source == "reacquired" and (previous is None or previous.source != "reacquired"):
            reacquisitions += 1
        if point.box is None:
            if previous is not None and previous.box is None:
                segments[-1][1] = point.t  # the stretch goes on: move its end
            else:
                segments.append([point.t, point.t])  # a new stretch starts (and so far ends) here
        previous = point
    found = sum(1 for point in points if point.box is not None)
    return {
        "coverage": found / len(points) if points else 0.0,
        "reacquisitions": reacquisitions,
        "lost_segments": segments,
    }
