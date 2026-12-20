// Small helpers for the plays page: trimming rules, reel order, and the "hot line" on the chart.
// No React in here, so every function is plain input -> output and easy to check by hand.

import type { Play, ScoreSecond } from "@/lib/api";

// These mirror the backend's rules (clipit/plays.py and the PATCH /plays route), so the page can
// explain a problem before asking the server. The server still checks everything.
export const MIN_HOT_SCORE = 0.3;
export const HOT_PERCENTILE = 85;
export const TRIM_STEP_SECONDS = 0.5;
export const MIN_CLIP_SECONDS = 2;
export const MAX_CLIP_SECONDS = 15;
export const MAX_REEL_CLIPS = 20;
export const MAX_REEL_CLIP_SECONDS = 180;
export const TITLE_CARD_SECONDS = 3;

function clamp(value: number, low: number, high: number): number {
  return Math.min(Math.max(value, low), high);
}

/** Round to 0.1 s, so adding 0.5 a few times never drifts to 12.499999. */
export function roundTenth(seconds: number): number {
  return Math.round(seconds * 10) / 10;
}

export function playLength(play: { start: number; end: number }): number {
  return play.end - play.start;
}

/**
 * The score a second needs to count as "hot" (the dashed line on the chart): the 85th percentile
 * of all seconds, but never below 0.3. Same formula as hot_threshold() in the backend.
 */
export function hotThreshold(totals: number[]): number {
  if (totals.length === 0) return MIN_HOT_SCORE;
  const sorted = [...totals].sort((a, b) => a - b);
  // "Linear" percentile, like numpy: slide between the two nearest values.
  const position = (HOT_PERCENTILE / 100) * (sorted.length - 1);
  const low = Math.floor(position);
  const high = Math.ceil(position);
  const value = sorted[low] + (sorted[high] - sorted[low]) * (position - low);
  return Math.max(MIN_HOT_SCORE, value);
}

/** The second (index into Plays.seconds) that contains time t. */
export function secondIndexAt(seconds: ScoreSecond[], t: number): number {
  if (seconds.length === 0) return 0;
  return clamp(Math.floor(t), 0, seconds.length - 1);
}

/** The play whose window contains time t, if any. Plays never overlap, so there is at most one. */
export function playAt(plays: Play[], t: number): Play | null {
  return plays.find((play) => t >= play.start && t < play.end) ?? null;
}

export type TrimEdge = "start" | "end";
export type TrimResult = { ok: true; start: number; end: number } | { ok: false; message: string };

/**
 * Move one edge of a play by `delta` seconds and check the result against the server's rules:
 * 0 <= start < end <= duration, and a clip lasts 2 to 15 seconds.
 */
export function nudgeTrim(play: Play, edge: TrimEdge, delta: number, duration: number): TrimResult {
  // Round first, THEN keep inside the game: in a 30.06 s game, 29.6 + 0.5 must become 30.06
  // (the very end), not 30.1, which is after the end and the server would refuse.
  const start = edge === "start" ? clamp(roundTenth(play.start + delta), 0, duration) : play.start;
  const end = edge === "end" ? clamp(roundTenth(play.end + delta), 0, duration) : play.end;
  if (start === play.start && end === play.end) {
    const where = edge === "start" ? "starts at the beginning" : "ends at the end";
    return { ok: false, message: `This clip already ${where} of the game.` };
  }
  const length = roundTenth(end - start);
  if (length < MIN_CLIP_SECONDS || length > MAX_CLIP_SECONDS) {
    return {
      ok: false,
      message: `A clip has to be ${MIN_CLIP_SECONDS} to ${MAX_CLIP_SECONDS} seconds long. That change would make it ${length.toFixed(1)} s.`,
    };
  }
  return { ok: true, start, end };
}

/** True when the user moved a play's start or end away from what ClipIt found. */
export function isTrimmed(play: Play): boolean {
  return play.start !== play.original.start || play.end !== play.original.end;
}

/**
 * The kept plays in reel order. Until the user reorders, that's best first (rank order).
 * After a reorder we follow `customOrder`; plays kept later go at the end.
 */
export function reelPlays(plays: Play[], customOrder: string[] | null): Play[] {
  const kept = plays.filter((play) => play.status === "approved").sort((a, b) => a.rank - b.rank);
  if (!customOrder) return kept;
  const position = new Map(customOrder.map((id, index) => [id, index]));
  const ordered = kept.filter((play) => position.has(play.id)).sort((a, b) => position.get(a.id)! - position.get(b.id)!);
  const newer = kept.filter((play) => !position.has(play.id));
  return [...ordered, ...newer];
}

/** Swap the play at `index` with its neighbour above (-1) or below (+1). Returns the new id order. */
export function moveInOrder(ids: string[], index: number, direction: -1 | 1): string[] {
  const target = index + direction;
  if (index < 0 || index >= ids.length || target < 0 || target >= ids.length) return ids;
  const next = [...ids];
  [next[index], next[target]] = [next[target], next[index]];
  return next;
}

/** Seconds of game footage in the reel (the title card not included). */
export function totalClipSeconds(plays: Play[]): number {
  return plays.reduce((sum, play) => sum + playLength(play), 0);
}

/**
 * Why "Make my reel" can't be pressed yet, or null when it can.
 * Same limits as the server: 1 to 20 clips, at most 180 seconds of footage.
 */
export function reelBlocker(plays: Play[]): string | null {
  if (plays.length === 0) return "Keep at least one play to make a reel.";
  if (plays.length > MAX_REEL_CLIPS) return `A reel can have at most ${MAX_REEL_CLIPS} clips. Skip a few plays.`;
  const seconds = totalClipSeconds(plays);
  if (seconds > MAX_REEL_CLIP_SECONDS) {
    return `A reel can have at most ${MAX_REEL_CLIP_SECONDS / 60} minutes of clips (you have ${Math.ceil(seconds)} seconds). Skip or trim a few plays.`;
  }
  return null;
}
