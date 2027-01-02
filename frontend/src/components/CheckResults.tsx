"use client";

import Link from "next/link";
import { useId, type RefObject } from "react";
import { checkLines } from "@/lib/checkText";
import { formatClockTenths } from "@/lib/format";
import type { CheckResult, CheckVerdict } from "@/lib/verifyApi";
import { SignedPlayer } from "@/components/SignedPlayer";
import { secondaryButton } from "@/components/buttonStyles";

type Banner = { mark: string; title: string; box: string; heading: string };

const GREEN = { box: "border-emerald-300 bg-emerald-50", heading: "text-emerald-950" };
const AMBER = { box: "border-amber-300 bg-amber-50", heading: "text-amber-950" };
const RED = { box: "border-red-300 bg-red-50", heading: "text-red-900" };

// Color is never the only signal: every verdict and line also starts with a mark and says it in words.
const VERDICTS: Record<CheckVerdict, Banner> = {
  verified: { mark: "✅", title: "Verified: this matches the signed reel", ...GREEN },
  partial: { mark: "✅", title: "What's in this video matches the signed reel", ...GREEN },
  altered: { mark: "❌", title: "Altered: parts of this video don't match", ...RED },
  not_found: { mark: "❌", title: "Not found: we couldn't match this video", ...RED },
  unclear: { mark: "⚠️", title: "We can't tell", ...AMBER },
};

// The clips are fine, but a person has to read the name. A green check mark would tell them not to bother.
const LOOK_AT_THE_CARD: Banner = { mark: "⚠️", title: "The clips match, but check the title card yourself", ...AMBER };

// When the signed record itself was changed, matching against it proves nothing, whatever the verdict.
const UNTRUSTED: Banner = { mark: "❌", title: "Can't be verified: the reel's signed record was changed", ...RED };

function bannerFor(result: CheckResult): Banner {
  if (result.signature_valid === false) return UNTRUSTED;
  if (result.verdict === "partial" && result.title_card?.status === "unclear") return LOOK_AT_THE_CARD;
  return VERDICTS[result.verdict];
}

/** Whose reel the file was compared with, from the SIGNED record. */
function whoseReel(verdict: CheckVerdict, name: string): string {
  if (verdict === "altered") return `The clips that match are from ${name}'s reel`;
  if (verdict === "unclear") return `Compared with ${name}'s signed reel`;
  return `This is ${name}'s reel`;
}

/** The emoji in front of a line. Screen readers get the words "OK", "Problem" or "Note" instead. */
function mark(good: boolean | null): string {
  return good === null ? "➖" : good ? "✅" : "❌";
}

/** The verdict, then one line for the title card, each clip, and each stretch that isn't part of the reel. */
export function CheckResults({ result, headingRef }: { result: CheckResult; headingRef: RefObject<HTMLHeadingElement | null> }) {
  const headingId = useId();
  const trusted = result.signature_valid !== false;
  const banner = bannerFor(result);
  // A changed record's name proves nothing, and a file that doesn't match isn't anyone's reel.
  const player = trusted && result.verdict !== "not_found" ? result.player : null;
  const partOfReel = trusted && result.verdict === "partial" && result.clips.some((clip) => clip.status !== "match");
  const lines = checkLines(result);

  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-4">
      <div className={`flex flex-col gap-1 rounded-2xl border p-5 ${banner.box}`}>
        {/* tabIndex -1 lets the form move focus here when the result arrives. */}
        <h2 id={headingId} ref={headingRef} tabIndex={-1} className={`text-2xl font-bold tracking-tight focus:outline-none ${banner.heading}`}>
          <span aria-hidden="true" className="mr-2">{banner.mark}</span>
          {banner.title}
        </h2>
        <p className={banner.heading}>
          {result.summary}
          {partOfReel && " That's normal if you were sent part of the reel."}
        </p>
      </div>

      {player && (
        <div className="flex flex-col gap-2">
          <h3 className="text-lg font-bold tracking-tight break-words text-slate-900">{whoseReel(result.verdict, player.name)}</h3>
          <SignedPlayer player={player} />
        </div>
      )}

      {result.exact_copy && trusted && (
        <p className="text-sm font-medium text-emerald-900">
          <span aria-hidden="true" className="mr-1.5">✅</span>Exact copy of the signed reel: the same file ClipIt made, byte for byte.
        </p>
      )}

      {lines.length > 0 && (
        <ul aria-label="What we found" className="flex flex-col divide-y divide-slate-100 rounded-xl border border-slate-200 bg-white px-4 shadow-sm">
          {lines.map((line) => (
            <li key={line.key} className="flex gap-2 py-3">
              <span aria-hidden="true">{mark(line.good)}</span>
              <div className="min-w-0 break-words">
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
        {player && !result.reel_id && (
          <p className="text-sm text-slate-700">
            There is also a blurred reel of this game, so we don&apos;t link to this one from here. If it was sent to
            you, use the verify link on its badge.
          </p>
        )}
        <p className="text-xs text-slate-500">
          Your file: {formatClockTenths(result.upload.duration)} long, {result.upload.width}×{result.upload.height}.
          Every frame is compared. It fits when at most {result.threshold} of its 64 fingerprint bits differ, which
          allows for re-compression, resizing and blurring. In reels made since January 2027, it also has to fit tiny
          pictures that show roughly where the players are. Only the broad picture is compared: small details
          aren&apos;t, including who is sharp in a blurred copy, and neither is the sound.
        </p>
      </div>
    </section>
  );
}
