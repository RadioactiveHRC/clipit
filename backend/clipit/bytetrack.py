"""A small ByteTrack-style tracker: gives each person a "track id" that stays the same frame to frame.

Why our own? The "supervision" package (0.34) no longer ships ByteTrack, and Ultralytics'
copy tries to pip-install an extra package the first time it runs. The idea fits in one file:

1. Guess where every known person is now (their last box, moved by their recent speed).
2. Round 1: match the CONFIDENT detections to those guesses, biggest overlap first.
3. Round 2: match the remaining UNSURE detections (often someone half hidden) to people we saw in
   the previous frame. This second round is ByteTrack's big trick: a blurry, half-blocked player
   keeps their id instead of being thrown away.
4. Anything still unmatched becomes a new person with a new id.
5. People we haven't matched for LOST_SECONDS are forgotten.
"""

from __future__ import annotations

from dataclasses import dataclass

from .geometry import Box, center, iou, shift

HIGH_CONF = 0.5  # detections at least this sure take part in round 1
MATCH_MIN_IOU = 0.2  # a detection must overlap the guess at least this much to count as a match
LOST_SECONDS = 1.0  # keep a vanished person's id this long, in case they reappear


@dataclass
class _Track:
    track_id: int
    box: Box
    velocity: tuple[float, float]  # pixels per sampled frame
    last_frame: int

    def guess(self, frame_no: int) -> Box:
        """Where this person probably is now if they kept moving the same way."""
        gap = frame_no - self.last_frame
        return shift(self.box, self.velocity[0] * gap, self.velocity[1] * gap)


def _greedy_match(tracks: list[_Track], det_indexes: list[int], boxes: list[Box], frame_no: int):
    """Pair tracks with detections, biggest overlap first. Returns [(track, detection index)]."""
    pairs = []
    for track in tracks:
        guess = track.guess(frame_no)
        for i in det_indexes:
            overlap = iou(guess, boxes[i])
            if overlap >= MATCH_MIN_IOU:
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
    """Feed it each sampled frame's person boxes in order; it returns a track id for every box."""

    def __init__(self, frame_rate: float, lost_seconds: float = LOST_SECONDS) -> None:
        self.max_lost_frames = max(1, round(frame_rate * lost_seconds))
        self.tracks: list[_Track] = []
        self.frame_no = 0
        self.next_id = 1

    def update(self, boxes: list[Box], confs: list[float]) -> list[int]:
        self.frame_no += 1
        ids: list[int | None] = [None] * len(boxes)
        confident = [i for i, conf in enumerate(confs) if conf >= HIGH_CONF]
        unsure = [i for i, conf in enumerate(confs) if conf < HIGH_CONF]

        # Round 1: confident detections vs everyone we know (including people lost a moment ago).
        matches = _greedy_match(self.tracks, confident, boxes, self.frame_no)
        matched = {track.track_id for track, _ in matches}
        # Round 2: unsure detections vs people who were still visible in the previous frame.
        recent = [t for t in self.tracks if t.track_id not in matched and t.last_frame == self.frame_no - 1]
        matches += _greedy_match(recent, unsure, boxes, self.frame_no)

        for track, i in matches:
            self._move(track, boxes[i])
            ids[i] = track.track_id
        result = []
        for i, track_id in enumerate(ids):
            if track_id is None:  # someone new walked into view (or we lost them for too long)
                track_id = self.next_id
                self.next_id += 1
                self.tracks.append(_Track(track_id, boxes[i], (0.0, 0.0), self.frame_no))
            result.append(track_id)
        self.tracks = [t for t in self.tracks if self.frame_no - t.last_frame <= self.max_lost_frames]
        return result

    def _move(self, track: _Track, box: Box) -> None:
        """Update a matched track's box and (smoothed) speed."""
        gap = self.frame_no - track.last_frame
        (old_x, old_y), (new_x, new_y) = center(track.box), center(box)
        vx, vy = (new_x - old_x) / gap, (new_y - old_y) / gap
        track.velocity = (0.5 * track.velocity[0] + 0.5 * vx, 0.5 * track.velocity[1] + 0.5 * vy)
        track.box, track.last_frame = box, self.frame_no
