// Milestone 4 types: plays and reels. They must match the backend's JSON exactly (snake_case keys).
// They live in their own file to keep api.ts short; import them from "@/lib/api" like the others.

/**
 * How exciting one second of the game looks. Second t covers [t, t + 1).
 * Every value is 0..1: speed = your burst of speed, ball = the ball was near you,
 * audio = the crowd got loud, visible = how much of that second we could see you, total = the mix.
 */
export type ScoreSecond = {
  t: number;
  speed: number;
  ball: number;
  audio: number;
  visible: number;
  total: number;
};

/** pending = not decided yet, approved = "Keep" (goes in the reel), rejected = "Skip". */
export type PlayStatus = "pending" | "approved" | "rejected";

/** One highlight ClipIt found. start/end are seconds in the full game film (after any trim). */
export type Play = {
  id: string; // "p1", "p2", ...
  start: number;
  end: number;
  peak_t: number; // the most exciting second inside the play
  score: number; // 0..1
  rank: number; // 1 = best
  reasons: string[]; // plain English, e.g. "Burst of speed"
  breakdown: { speed: number; ball: number; audio: number }; // the signals at the peak second
  status: PlayStatus;
  original: { start: number; end: number }; // before any trim, for "Reset"
};

/** Who is in the reel. Shown on the title card. */
export type PlayerInfo = {
  name: string;
  number: string; // jersey number, 0-3 digits ("" = none)
  position: string; // "" = none
  grad_year: number | null;
};

export type Plays = {
  video_id: string;
  created_at: string; // when these plays were found; a reel request sends it back (ids change each time)
  stale: boolean; // true when the track was fixed after these plays were found
  has_audio: boolean; // false when the film has no sound, so the crowd signal isn't used
  weights: { speed: number; ball: number; audio: number };
  seconds: ScoreSecond[];
  plays: Play[]; // best first
};

/** One clip inside a finished reel, and where it came from in the full game. */
export type ReelClip = {
  index: number;
  play_id: string | null;
  source_start: number; // seconds in the full game film
  source_end: number;
  reel_start: number; // seconds in the reel
  reel_end: number;
};

export type ReelStatus = "rendering" | "done" | "error";

/**
 * A reel as anyone with its link sees it (GET /api/reels/<id>). It never says which game film it
 * came from: the film's id would open the whole game.
 */
export type PublicReel = {
  reel_id: string;
  status: ReelStatus;
  waiting?: boolean; // "rendering", but another job is using the computer: this one hasn't started
  error: string | null;
  progress: number; // 0..1
  created_at: string; // ISO 8601 UTC
  player: PlayerInfo;
  short_url: string; // e.g. "localhost:3000/v/k3j9x2m4qa" (no https://)
  width: number;
  height: number;
  fps: number;
  duration: number | null; // seconds, once it's done
  title_card_seconds: number;
  clips: ReelClip[];
  blur_others: boolean; // people with the link see everybody but the athlete blurred
  sharp_shares?: number[]; // finished blurred reels: how much of each clip the athlete is sharp in (0..1)
};

/**
 * A reel as its owner sees it, from the game film's own address (/api/videos/<id>/reels).
 * original_url: where the unblurred reel is, when the public one is blurred. Keep it secret.
 */
export type Reel = PublicReel & { video_id: string; original_url?: string };

/** What "Make my reel" sends. The plays go in the reel in this order. */
export type ReelOrder = {
  player: PlayerInfo;
  play_ids: string[];
  plays_created_at: string; // lets the server refuse if plays were found again since the page loaded
  blur_others: boolean;
};
