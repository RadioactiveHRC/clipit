// Turns a "Check a reel" result into the lines people read. Only words here: CheckResults.tsx draws them.

import { formatClockTenths } from "@/lib/format";
import type { CheckClip, CheckResult, CheckVerdict } from "@/lib/verifyApi";

/** good: true = checks out, false = a problem, null = worth knowing, but not a problem. */
export type Line = { key: string; at: number; good: boolean | null; text: string; detail?: string };

/** "0:09–0:15.5": tenths only where a time isn't a whole second. */
function formatRange(start: number, end: number): string {
  return `${formatClockTenths(start)}–${formatClockTenths(end)}`;
}

const CLOSE_TOGETHER = 1; // seconds
const MOST_MOMENTS = 6;

/** "0:12–0:12.3, 0:17 and 3 more": moments less than a second apart are said as one stretch. */
function formatMoments(times: number[]): string {
  const stretches: [start: number, end: number][] = [];
  for (const time of [...times].sort((a, b) => a - b)) {
    const last = stretches.at(-1);
    if (last && time - last[1] < CLOSE_TOGETHER) last[1] = time;
    else stretches.push([time, time]);
  }
  const shown = stretches
    .slice(0, MOST_MOMENTS)
    .map(([start, end]) => (formatClockTenths(start) === formatClockTenths(end) ? formatClockTenths(start) : formatRange(start, end)))
    .join(", ");
  return stretches.length > MOST_MOMENTS ? `${shown} and ${stretches.length - MOST_MOMENTS} more` : shown;
}

/** One readable line for a clip. */
function clipLine(clip: CheckClip, verdict: CheckVerdict): Line {
  const n = clip.index + 1;
  const key = `clip-${clip.index}`;
  const at = clip.found_start ?? Infinity; // missing clips go last
  const source = formatRange(clip.source_start, clip.source_end);
  const found =
    clip.found_start !== null && clip.found_end !== null ? ` (${formatRange(clip.found_start, clip.found_end)} in your file)` : "";
  switch (clip.status) {
    case "match":
      return { key, at, good: true, text: `Clip ${n} matches the full game at ${source}${found}` };
    case "trimmed":
      return {
        key,
        at,
        good: null,
        text: `Clip ${n} is cut short`,
        detail: `What's there${found} matches the full game. The whole clip is ${source} in the full game.`,
      };
    case "altered": {
      const moments = clip.altered_at.length > 0 ? formatMoments(clip.altered_at) : "several moments";
      if (verdict === "unclear") {
        return { key, at, good: null, text: `Clip ${n}: some frames can't be matched, at ${moments}` };
      }
      // Every frame is compared. The half-second checkpoints are the ones you can look up in the
      // signed record, so we only mention them when some of them failed.
      const checkpoints = clip.passed < clip.checked ? ` ${clip.passed} of ${clip.checked} checkpoints matched.` : "";
      return {
        key,
        at,
        good: false,
        text: `Clip ${n}: edited or changed at ${moments}`,
        detail: `It should match the full game at ${source}${found}.${checkpoints}`,
      };
    }
    case "missing":
      // Expected when someone sent only part of the reel, so then it isn't a problem.
      return verdict === "partial" || verdict === "unclear"
        ? { key, at, good: null, text: `Clip ${n} isn't in your file` }
        : { key, at, good: false, text: `Clip ${n} not found in your file` };
  }
}

const AT_THE_START = 0.2; // seconds

function startsWithSomethingElse(result: CheckResult): boolean {
  return result.unexplained.some(([start]) => start < AT_THE_START);
}

/** The title card line: the one place the athlete's name is in the video. */
function titleLine(result: CheckResult): Line | null {
  const card = result.title_card;
  if (!card || result.verdict === "not_found") return null;
  const key = "title";
  const at = card.start ?? 0;
  const where = card.start !== null && card.end !== null ? ` (${formatRange(card.start, card.end)} in your file)` : "";
  const name = (result.signature_valid !== false && result.player?.name) || "this athlete"; // a changed record's name proves nothing
  switch (card.status) {
    case "match":
      return { key, at, good: true, text: `The title card matches the one ClipIt made for ${name}${where}` };
    case "changed":
      return {
        key,
        at,
        good: false,
        text: `The title card was changed${where}`,
        detail: "It isn't the card ClipIt made for this reel: something on it is different.",
      };
    case "unclear":
      return {
        key,
        at,
        good: null,
        text: `The title card can't be compared${where}`,
        detail: `It's too blurry, the picture was cropped, or something is drawn over it. Read it yourself: this reel was made for ${name}.`,
      };
    case "cut":
      // A card with other words on it can look too different to be compared at all, so don't say "no card".
      return startsWithSomethingElse(result)
        ? {
            key,
            at: -1,
            good: result.verdict === "unclear" ? null : false,
            text: `The title card ClipIt made for ${name} isn't in your file`,
            detail: "The file starts with something else. If that is a card with another name on it, don't trust it.",
          }
        : { key, at: -1, good: null, text: `Your file doesn't have the title card with ${name}'s name on it` };
  }
}

/** Real clips in another order still check out, but the person should know somebody moved them. */
function orderLine(result: CheckResult): Line | null {
  if (result.verdict !== "verified" && result.verdict !== "partial") return null;
  const starts = result.clips.flatMap((clip) => (clip.found_start === null ? [] : [clip.found_start]));
  if (starts.every((start, i) => i === 0 || start > starts[i - 1])) return null;
  return {
    key: "order",
    at: result.upload.duration,
    good: null,
    text: "The clips are in a different order than in the signed reel",
  };
}

/** A line for the title card, each clip, and each stretch that isn't part of the reel, in file order. */
export function checkLines(result: CheckResult): Line[] {
  const title = titleLine(result);
  const order = orderLine(result);
  const unclear = result.verdict === "unclear"; // bad quality could be the reason, so we accuse nobody
  const lines: Line[] = [
    ...(title ? [title] : []),
    ...result.clips.map((clip) => clipLine(clip, result.verdict)),
    ...result.unexplained.map(([start, end]) => ({
      key: `extra-${start}`,
      at: start,
      good: unclear ? null : false,
      text: unclear
        ? `${formatRange(start, end)} of your file can't be matched`
        : `${formatRange(start, end)} of your file isn't part of the signed reel`,
    })),
    ...(order ? [order] : []),
  ];
  return (
    lines
      // Matching a changed record proves nothing, so then nothing gets a ✅ (problems keep their ❌).
      .map((line) => (result.signature_valid === false && line.good ? { ...line, good: null } : line))
      .sort((a, b) => a.at - b.at)
  );
}
