"use client";

import Link from "next/link";
import { useId, type RefObject } from "react";
import { formatClockTenths } from "@/lib/format";
import { playerTagline } from "@/lib/playerInfo";
import type { CheckClip, CheckResult, CheckVerdict } from "@/lib/verifyApi";
import { secondaryButton } from "@/components/buttonStyles";

type Banner = { mark: string; title: string; box: string; heading: string };

const GREEN = { box: "border-emerald-300 bg-emerald-50", heading: "text-emerald-950" };
const RED = { box: "border-red-300 bg-red-50", heading: "text-red-900" };

// Color is never the only signal: every verdict and line also starts with ✅ / ❌ and says it in words.
const VERDICTS: Record<CheckVerdict, Banner> = {
  verified: { mark: "✅", title: "Verified: this matches the signed reel", ...GREEN },
  partial: { mark: "✅", title: "Real footage, but only part of the reel", ...GREEN },
  altered: { mark: "❌", title: "Altered: parts of this video don't match", ...RED },
  not_found: { mark: "❌", title: "Not found: we couldn't match this video", ...RED },
};

// When the signed record itself was changed, matching against it proves nothing, whatever the verdict.
const UNTRUSTED: Banner = { mark: "❌", title: "Can't be verified: the reel's signed record was changed", ...RED };

const TOO_CHANGED = "it was changed too much to recognize (for example mirrored, cropped or zoomed in)";

/** One sentence under the verdict that says what it means for the person checking. */
function explain(result: CheckResult): string {
  if (result.signature_valid === false) return result.summary;
  const whole = result.clips.filter((clip) => clip.status === "match").length;
  switch (result.verdict) {
    case "verified":
      return "Every clip in your file matches the full game film it claims to come from, frame by frame, and your file has no other footage in it. Only the picture is checked, not the sound.";
    case "partial":
      return `Everything in your file checks out, but it has only ${whole} of the reel's ${result.clips.length} clips in full. That's normal if you were sent part of the reel.`;
    case "altered":
      return result.title_card?.status === "changed"
        ? "The title card isn't the one ClipIt made for this athlete: the name or details on it were changed."
        : "Parts of your file don't match the signed reel: a clip was edited, or footage that isn't part of the reel was added. The list below shows where.";
    case "not_found":
      return result.reel_id
        ? `None of this reel's clips are in your file. It may be a different video, or ${TOO_CHANGED}.`
        : `Your file doesn't match any reel signed by ClipIt. It may not be a ClipIt reel, or ${TOO_CHANGED}.`;
  }
}

/** "This is José Martínez's reel (#10 · Midfielder · Class of 2028)", from the SIGNED record. */
function playerLine(result: CheckResult): string | null {
  // A changed record's name proves nothing, and a file that doesn't match isn't anyone's reel.
  if (!result.player || result.signature_valid === false || result.verdict === "not_found") return null;
  const tagline = playerTagline(result.player);
  const whose = `${result.player.name}'s reel${tagline ? ` (${tagline})` : ""}`;
  return result.verdict === "altered" ? `The clips that match are from ${whose}.` : `This is ${whose}.`;
}

/** "0:09–0:15.5": tenths only where a time isn't a whole second. */
function formatRange(start: number, end: number): string {
  return `${formatClockTenths(start)}–${formatClockTenths(end)}`;
}

/** "0:17, 0:18.4 and 3 more". */
function formatMoments(times: number[]): string {
  const unique = [...new Set(times.map(formatClockTenths))];
  const shown = unique.slice(0, 6).join(", ");
  return unique.length > 6 ? `${shown} and ${unique.length - 6} more` : shown;
}

type Line = { key: string; at: number; good: boolean | null; text: string; detail?: string };

/** One readable line for a clip. good = null means "not a problem" (a missing clip in a partial check). */
function clipLine(clip: CheckClip, verdict: CheckVerdict): Line {
  const n = clip.index + 1;
  const source = formatRange(clip.source_start, clip.source_end);
  const key = `clip-${clip.index}`;
  const at = clip.found_start ?? Infinity; // missing clips go last
  const found =
    clip.found_start !== null && clip.found_end !== null ? formatRange(clip.found_start, clip.found_end) : null;
  if (clip.status === "match") {
    return { key, at, good: true, text: `Clip ${n} matches the full game at ${source}${found ? ` (${found} in your file)` : ""}` };
  }
  if (clip.status === "trimmed") {
    return {
      key,
      at,
      good: null,
      text: `Clip ${n} is cut short by the start or end of your file`,
      detail: `What's there${found ? ` (${found} in your file)` : ""} matches the full game. The whole clip is ${source} in the full game.`,
    };
  }
  if (clip.status === "altered") {
    const moments = clip.altered_at.length > 0 ? formatMoments(clip.altered_at) : "several moments";
    // Every frame is compared. The half-second checkpoints are the ones you can look up in the
    // signed record, so we only mention them when some of them failed.
    const checkpoints = clip.passed < clip.checked ? ` ${clip.passed} of ${clip.checked} checkpoints matched.` : "";
    return {
      key,
      at,
      good: false,
      text: `Clip ${n}: edited or changed at ${moments}`,
      detail: `It should match the full game at ${source}${found ? ` (found at ${found} in your file)` : ""}.${checkpoints}`,
    };
  }
  // Missing. In a "partial" result that's expected (someone sent part of the reel), so it isn't a ❌.
  return verdict === "partial"
    ? { key, at, good: null, text: `Clip ${n} isn't in your file` }
    : { key, at, good: false, text: `Clip ${n} not found in your file` };
}

/** The title card line: the one place the athlete's name is in the video. */
function titleLine(result: CheckResult): Line | null {
  const card = result.title_card;
  if (!card || result.verdict === "not_found") return null;
  const where = card.start !== null && card.end !== null ? ` (${formatRange(card.start, card.end)} in your file)` : "";
  const name = (result.signature_valid !== false && result.player?.name) || "this athlete"; // a changed record's name proves nothing
  if (card.status === "match") {
    return { key: "title", at: card.start ?? 0, good: true, text: `The title card is the one ClipIt made for ${name}${where}` };
  }
  if (card.status === "changed") {
    return {
      key: "title",
      at: card.start ?? 0,
      good: false,
      text: `The title card was changed${where}`,
      detail: `It isn't the card ClipIt made for ${name}: the name, number, position or class year on it is different.`,
    };
  }
  return { key: "title", at: -1, good: null, text: "Your file has no title card (the card with the athlete's name)" };
}

/** The emoji in front of a line. Screen readers get the words "OK", "Problem" or "Note" instead. */
function mark(good: boolean | null): string {
  return good === null ? "➖" : good ? "✅" : "❌";
}

/** The verdict, then one line for the title card, each clip, and each stretch that isn't part of the reel. */
export function CheckResults({ result, headingRef }: { result: CheckResult; headingRef: RefObject<HTMLHeadingElement | null> }) {
  const headingId = useId();
  const banner = result.signature_valid === false ? UNTRUSTED : VERDICTS[result.verdict];
  const player = playerLine(result);
  const title = titleLine(result);
  const lines: Line[] = [
    ...(title ? [title] : []),
    ...result.clips.map((clip) => clipLine(clip, result.verdict)),
    ...result.unexplained.map(([start, end]) => ({
      key: `extra-${start}`,
      at: start,
      good: false,
      text: `${formatRange(start, end)} of your file isn't part of the signed reel`,
    })),
  ]
    // Matching a changed record proves nothing, so then nothing gets a ✅ (problems keep their ❌).
    .map((line) => (result.signature_valid === false && line.good ? { ...line, good: null } : line))
    .sort((a, b) => a.at - b.at); // in the order they happen in your file; missing clips last

  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-4">
      <div className={`flex flex-col gap-1 rounded-2xl border p-5 ${banner.box}`}>
        {/* tabIndex -1 lets the form move focus here when the result arrives. */}
        <h2 id={headingId} ref={headingRef} tabIndex={-1} className={`text-2xl font-bold tracking-tight focus:outline-none ${banner.heading}`}>
          <span aria-hidden="true" className="mr-2">{banner.mark}</span>
          {banner.title}
        </h2>
        {player && <p className={`font-semibold ${banner.heading}`}>{player}</p>}
        <p className={banner.heading}>{explain(result)}</p>
      </div>

      {result.exact_copy && result.signature_valid !== false && (
        <p className="text-sm font-medium text-emerald-900">
          <span aria-hidden="true" className="mr-1.5">✅</span>Exact copy of the signed reel: the same file ClipIt made, byte for byte.
        </p>
      )}

      {lines.length > 0 && (
        <ul aria-label="What we found" className="flex flex-col divide-y divide-slate-100 rounded-xl border border-slate-200 bg-white px-4 shadow-sm">
          {lines.map((line) => (
            <li key={line.key} className="flex gap-2 py-3">
              <span aria-hidden="true">{mark(line.good)}</span>
              <div className="min-w-0">
                <p className={`font-medium ${line.good === false ? "text-red-900" : "text-slate-900"}`}>
                  <span className="sr-only">{line.good === false ? "Problem: " : line.good ? "OK: " : "Note: "}</span>
                  {line.text}
                </p>
                {line.detail && <p className="text-sm text-slate-600">{line.detail}</p>}
              </div>
            </li>
          ))}
        </ul>
      )}

      <div className="flex flex-col items-start gap-2">
        {result.reel_id && (
          <Link href={`/v/${encodeURIComponent(result.reel_id)}`} className={secondaryButton}>
            Open this reel&apos;s verify page
          </Link>
        )}
        <p className="text-xs text-slate-500">
          Your file: {formatClockTenths(result.upload.duration)} long, {result.upload.width}×{result.upload.height}.
          Every frame is compared. Two pictures count as the same when at most {result.threshold} of their 64
          fingerprint bits differ, which allows for re-compression and resizing but not for edits. Only the picture
          is checked, not the sound.
        </p>
      </div>
    </section>
  );
}
