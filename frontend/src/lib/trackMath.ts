// Small math helpers for showing a track. There's no React in here, so each function
// is plain input -> output and easy to check by hand.

import type { BoxCorners, TrackPoint, TrackSource } from "@/lib/api";

function clamp(value: number, low: number, high: number): number {
  return Math.min(Math.max(value, low), high);
}

/** Index of the first point at or after time t (points are sorted by t). Binary search, so 6,000 points is instant. */
function firstAtOrAfter(points: TrackPoint[], t: number): number {
  let low = 0;
  let high = points.length;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (points[mid].t < t) low = mid + 1;
    else high = mid;
  }
  return low;
}

export type BoxAtTime = { box: BoxCorners; source: TrackSource };

/**
 * Where to draw the followed player at video time t.
 * The track has ~10 points per second but the screen redraws ~60 times per second, so between
 * two found points we slide the box part of the way. That makes it glide instead of jump.
 * sampleSeconds is the gap between points (1 / sample_fps).
 */
export function boxAt(points: TrackPoint[], t: number, sampleSeconds: number): BoxAtTime | null {
  if (points.length === 0) return null;
  const i = firstAtOrAfter(points, t);
  const before = points[i - 1];
  const after = points[i];

  // Two neighbouring found points around t: blend them.
  const gap = before && after ? after.t - before.t : 0;
  if (before?.box && after?.box && gap > 0 && gap <= sampleSeconds * 1.5) {
    const f = (t - before.t) / gap; // 0 at `before`, 1 at `after`
    const a = before.box;
    const b = after.box;
    const box: BoxCorners = [0, 1, 2, 3].map((k) => a[k] + (b[k] - a[k]) * f) as BoxCorners;
    return { box, source: f < 0.5 ? before.source : after.source };
  }

  // Otherwise use whichever point is closest, but only if it's really close (not past the end).
  const nearest = !before || (after && after.t - t < t - before.t) ? after : before;
  if (!nearest?.box || Math.abs(nearest.t - t) > sampleSeconds) return null;
  return { box: nearest.box, source: nearest.source };
}

export type Rect = { left: number; top: number; width: number; height: number };

/**
 * Where the picture really sits inside a <video> element. Videos use object-fit: contain,
 * so when the element's shape differs from the film's shape you get black bars on two sides.
 * Boxes must be placed inside the picture, not inside the whole element.
 */
export function contentRect(elementW: number, elementH: number, videoW: number, videoH: number): Rect {
  if (videoW <= 0 || videoH <= 0) return { left: 0, top: 0, width: elementW, height: elementH };
  const scale = Math.min(elementW / videoW, elementH / videoH);
  const width = videoW * scale;
  const height = videoH * scale;
  return { left: (elementW - width) / 2, top: (elementH - height) / 2, width, height };
}

/** The three colors on the timeline. An anchor is a moment you confirmed, so it counts as found. */
export type SegmentKind = "found" | "reacquired" | "lost";

export function kindOf(source: TrackSource): SegmentKind {
  if (source === "reacquired") return "reacquired";
  if (source === "lost") return "lost";
  return "found";
}

export type Segment = { kind: SegmentKind; start: number; end: number };

/**
 * Group neighbouring points of the same kind into timeline segments.
 * Each point stands for half a sample before and after it, so segments touch with no gaps.
 */
export function buildSegments(points: TrackPoint[], sampleSeconds: number, duration: number): Segment[] {
  const half = sampleSeconds / 2;
  const segments: Segment[] = [];
  for (const point of points) {
    const kind = kindOf(point.source);
    const start = clamp(point.t - half, 0, duration);
    const end = clamp(point.t + half, 0, duration);
    const last = segments[segments.length - 1];
    if (last && last.kind === kind && start - last.end <= sampleSeconds) last.end = end;
    else segments.push({ kind, start, end });
  }
  return segments;
}

/** Total seconds we didn't know where you were. A gap [first, last] covers one extra sample for its last point. */
export function lostSeconds(lostSegments: [number, number][], sampleSeconds: number): number {
  return lostSegments.reduce((sum, [start, end]) => sum + Math.max(0, end - start) + sampleSeconds, 0);
}

const SHORTEST_GAP = 1; // seconds; shorter gaps don't matter for a clip
const FIRST_STEP = 2; // seconds; right at the start of a gap you're usually still hidden

/**
 * The next moment to show when you walk through the gaps, or null when there are none left after `after`.
 * It lies a little way into the first lost stretch still ahead. So after a tap that's in the next gap, and
 * after a skip ("I'm not in this picture") it's later in the same one. Skipping twice in a row makes the
 * steps grow (2, 2, 4, 8... seconds), so ten minutes of warm-up take a few taps and not hundreds.
 */
export function nextGapMoment(
  gaps: [number, number][],
  after: number,
  skipsInARow: number,
  sampleSeconds: number,
): number | null {
  const step = FIRST_STEP * 2 ** Math.max(0, skipsInARow - 1);
  for (const [start, lastLost] of gaps) {
    const from = Math.max(start, after);
    const left = lastLost + sampleSeconds - from;
    if (left >= SHORTEST_GAP) return from + Math.min(step, left / 2);
  }
  return null;
}

/** The gaps worth filling, longest first. */
export function gapsToFill(gaps: [number, number][], sampleSeconds: number): [number, number][] {
  const length = ([start, lastLost]: [number, number]) => lastLost + sampleSeconds - start;
  return gaps.filter((gap) => length(gap) >= SHORTEST_GAP).sort((a, b) => length(b) - length(a));
}
