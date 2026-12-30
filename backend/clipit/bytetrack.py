"""A small ByteTrack-style tracker: gives each person a "track id" that stays the same frame to frame.

Why our own? The "supervision" package (0.34) no longer ships ByteTrack, and Ultralytics'
copy tries to pip-install an extra package the first time it runs. The idea fits in one file:

1. Guess where every known person is now: their last box, moved the way the camera moved (camera.py) and
   then by their own recent speed.
2. Round 1: match the CONFIDENT detections to those guesses, biggest overlap first.
3. Round 2: match the remaining UNSURE detections (often someone half hidden) to people we saw a
   moment ago. This second round is ByteTrack's big trick: a blurry, half-blocked player keeps
   their id instead of being thrown away.
4. Anything still unmatched becomes a new person with a new id.
5. People we haven't matched for LOST_SECONDS are forgotten.

In both rounds an id never jumps to somebody in clearly different colors, however well the boxes
overlap. That is what happens when two players from different teams run past each other. The remembered
colors change a little with every look, so an id can still slide to somebody else slowly. That's why
tracking.py checks the jersey again (SAME_TRACK_MIN_SIMILARITY).
"""

from __future__ import annotations

from dataclasses import dataclass

from .camera import CameraMove
from .geometry import Box, blend, center, iou, shift
from .jersey import color_similarity

HIGH_CONF = 0.5  # detections at least this sure take part in round 1
MATCH_MIN_IOU = 0.2  # a detection must overlap the guess at least this much to count as a match
LOST_SECONDS = 1.0  # keep a vanished person's id this long, in case they reappear
# An unsure detection can only be somebody seen this recently. It was "in the look just before", but on
# real film half of the players are unsure, so one missed look ended their id. Measured on a school
# game: a player kept their id for the next second 64% of the time before these two rules, 76% after.
UNSURE_SECONDS = 0.3
MIN_SAME_PERSON_SIMILARITY = 0.5  # jerseys less alike than this belong to two different people
COLOR_LEARNING_RATE = 0.2  # how fast the remembered colors follow what we see


@dataclass
class _Track:
    track_id: int
    box: Box
    velocity: tuple[float, float]  # pixels per sampled frame, over the ground (not across the picture)
    last_frame: int
    colors: list[float]  # what they wear, see jersey.torso_histogram()

    def guess(self, frame_no: int) -> Box:
        """Where this person probably is now if they kept moving the same way."""
        gap = frame_no - self.last_frame
        return shift(self.box, self.velocity[0] * gap, self.velocity[1] * gap)


def _different_people(colors: list[float], others: list[float]) -> bool:
    """True if the jerseys clearly differ. A box too small to read colors from proves nothing."""
    readable = any(colors) and any(others)
    return readable and color_similarity(colors, others) < MIN_SAME_PERSON_SIMILARITY


def _greedy_match(
    tracks: list[_Track], det_indexes: list[int], boxes: list[Box], jerseys: list[list[float]], frame_no: int
):
    """Pair tracks with detections, biggest overlap first. Returns [(track, detection index)]."""
    pairs = []
    for track in tracks:
        guess = track.guess(frame_no)
        for i in det_indexes:
            overlap = iou(guess, boxes[i])
            if overlap >= MATCH_MIN_IOU and not _different_people(track.colors, jerseys[i]):
                pairs.append((overlap, track.track_id, i, track))
    pairs.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))  # ties broken the same way every time
    used_tracks, used_dets, matches = set(), set(), []
    for _, track_id, i, track in pairs:
        if track_id not in used_tracks and i not in used_dets:
            used_tracks.add(track_id)
            used_dets.add(i)
            matches.append((track, i))
    return matches


class ByteTracker:
    """Feed it each sampled frame's people in order; it returns a track id for every box."""

    def __init__(self, frame_rate: float) -> None:
        self.max_lost_frames = max(1, round(frame_rate * LOST_SECONDS))
        self.max_unsure_frames = max(1, round(frame_rate * UNSURE_SECONDS))
        self.tracks: list[_Track] = []
        self.frame_no = 0
        self.next_id = 1

    def update(
        self,
        boxes: list[Box],
        confs: list[float],
        jerseys: list[list[float]],
        camera: CameraMove | None = None,
    ) -> list[int]:
        """jerseys: each person's colors (jersey.torso_histogram), in the same order as the boxes.

        camera: how the camera moved since the frame before (None if we don't know). On two real games that
        we shook like a bad hand-held phone, it kept 1450 ids from being cut into 2800, and 430 into 820.
        """
        self.frame_no += 1
        if camera is not None:
            for track in self.tracks:
                track.box = camera.box(track.box)
        ids: list[int | None] = [None] * len(boxes)
        confident = [i for i, conf in enumerate(confs) if conf >= HIGH_CONF]
        unsure = [i for i, conf in enumerate(confs) if conf < HIGH_CONF]

        # Round 1: confident detections vs everyone we know (including people lost a moment ago).
        matches = _greedy_match(self.tracks, confident, boxes, jerseys, self.frame_no)
        matched = {track.track_id for track, _ in matches}
        # Round 2: unsure detections vs people who were still visible a moment ago.
        oldest = self.frame_no - self.max_unsure_frames
        recent = [t for t in self.tracks if t.track_id not in matched and t.last_frame >= oldest]
        matches += _greedy_match(recent, unsure, boxes, jerseys, self.frame_no)

        for track, i in matches:
            self._move(track, boxes[i], jerseys[i])
            ids[i] = track.track_id
        result = []
        for i, track_id in enumerate(ids):
            if track_id is None:  # someone new walked into view (or we lost them for too long)
                track_id = self.next_id
                self.next_id += 1
                self.tracks.append(_Track(track_id, boxes[i], (0.0, 0.0), self.frame_no, jerseys[i]))
            result.append(track_id)
        self.tracks = [t for t in self.tracks if self.frame_no - t.last_frame <= self.max_lost_frames]
        return result

    def _move(self, track: _Track, box: Box, colors: list[float]) -> None:
        """Update a matched track's box, (smoothed) speed and colors."""
        gap = self.frame_no - track.last_frame
        (old_x, old_y), (new_x, new_y) = center(track.box), center(box)
        vx, vy = (new_x - old_x) / gap, (new_y - old_y) / gap
        track.velocity = (0.5 * track.velocity[0] + 0.5 * vx, 0.5 * track.velocity[1] + 0.5 * vy)
        track.box, track.last_frame = box, self.frame_no
        track.colors = blend(track.colors, colors, COLOR_LEARNING_RATE) if any(track.colors) else colors
