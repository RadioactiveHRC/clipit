"""What the API says about a reel: to everybody with its link (PublicReel), and to its owner (Reel)."""

from __future__ import annotations

from pydantic import BaseModel


class PlayerInfo(BaseModel):
    name: str
    number: str
    position: str
    grad_year: int | None


class ReelClip(BaseModel):
    index: int
    play_id: str | None
    source_start: float
    source_end: float
    reel_start: float
    reel_end: float


class PublicReel(BaseModel):
    """A reel as anyone with its link sees it: never the film's id (that opens the whole game)."""

    reel_id: str
    status: str
    waiting: bool = False  # "rendering", but another job is using the computer: ours hasn't started
    error: str | None
    progress: float
    created_at: str
    player: PlayerInfo
    short_url: str
    width: int
    height: int
    fps: float
    duration: float | None
    title_card_seconds: float
    clips: list[ReelClip]
    blur_others: bool = False  # everybody but the athlete is blurred for people with the link
    # Only for a finished blurred reel: the share of each clip in which the tracker knew where the athlete
    # is. In the rest they are blurred too. (No secret: you see it when you watch the blurred clip.)
    sharp_shares: list[float] | None = None


class Reel(PublicReel):
    """A reel as its owner sees it, on the game's own pages (/videos/<id>/reels)."""

    video_id: str
    original_url: str | None = None  # only for a blurred reel: the secret address of the unblurred one
