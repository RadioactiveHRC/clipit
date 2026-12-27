"""Teammates wear the same jersey, so colors can say which TEAM somebody is on, but not who they are.

A Lookalikes object remembers who has been on screen together with the athlete. When the athlete is lost
and somebody in their colors turns up with a new tracker id, it answers one question by elimination:
"could this be one of the teammates instead?"

- Somebody who was in the same picture as the athlete can't BE the athlete.
- If every teammate who could have run to that spot by now is still visible somewhere, then the new person
  can only be the athlete. If one of them is missing too, it could be either, and we don't guess.

Before this, any match that was close by and soon was believed, and on real film about half of those were
somebody else. tracking.py tells where the numbers were measured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .geometry import center, iou
from .jersey import MIN_COLOR_SIMILARITY, color_similarity

if TYPE_CHECKING:  # only for type hints; tracking.py imports this file, so no import at runtime
    from .tracking import Person, SampledFrame

SAME_PERSON_MIN_IOU = 0.5  # two boxes that overlap this much are one person that YOLO boxed twice
RECENT_SECONDS = 1.0  # a teammate who was gone longer than this before the athlete vanished doesn't count
RUN_WIDTHS_PER_SECOND = 8.0  # a sprint: about 3 body heights a second, and a body is 0.4 as wide as tall
SPARE_WIDTHS = 1.0  # boxes wobble, so allow this much on top


@dataclass
class Lookalikes:
    with_athlete: set[int] = field(default_factory=set)  # everybody seen in the same picture, any colors
    # Those who wear the athlete's colors: tracker id -> when and where we last saw them.
    teammates: dict[int, tuple[float, tuple[float, float]]] = field(default_factory=dict)

    def note(self, frame: SampledFrame, athlete: Person, colors: list[float] | None) -> None:
        """Look around in a picture where we know who the athlete is."""
        for person in frame.people:
            if person.track_id is None or iou(person.box, athlete.box) >= SAME_PERSON_MIN_IOU:
                continue
            self.with_athlete.add(person.track_id)
            alike = color_similarity(colors, person.hist) >= MIN_COLOR_SIMILARITY
            if alike or person.track_id in self.teammates:
                self.teammates[person.track_id] = (frame.t, center(person.box))
        self.with_athlete.discard(athlete.track_id)
        self.teammates.pop(athlete.track_id, None)

    def one_could_be_at(
        self, spot: tuple[float, float], frame: SampledFrame, lost_since: float, width: float
    ) -> bool:
        """Is a teammate missing who could have run to this spot? (width: how wide the athlete's box is)"""
        visible = {person.track_id for person in frame.people}
        for track_id, (t, place) in self.teammates.items():
            if track_id in visible or abs(t - lost_since) > RECENT_SECONDS + 1e-6:
                continue
            run = RUN_WIDTHS_PER_SECOND * abs(frame.t - t) + SPARE_WIDTHS
            if math.dist(place, spot) <= run * width:
                return True
        return False
