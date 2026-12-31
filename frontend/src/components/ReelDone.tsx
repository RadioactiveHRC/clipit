"use client";

import Link from "next/link";
import { useEffect, useId, useRef, useState } from "react";
import { reelThumbUrl, reelVideoUrl, type PublicReel, type ReelClip } from "@/lib/api";
import { formatClockTenths, formatMadeAt } from "@/lib/format";
import { playerTagline } from "@/lib/playerInfo";
import { usePauseWhenHidden } from "@/lib/usePauseWhenHidden";
import { apiFileUrl } from "@/lib/verifyApi";
import { OwnerBlurNote, VisitorBlurNote } from "@/components/BlurNotes";
import { primaryButton, secondaryButton } from "@/components/buttonStyles";

type ReelDoneProps = {
  reel: PublicReel;
  playsHref: string | null; // the owner's plays page, when this browser remembers which game film it is
  originalUrl: string | null; // the unblurred reel, when the public one is blurred and this is the owner's browser
};

/** The finished reel: the video, a download, the verify link, and where every clip came from. */
export function ReelDone({ reel, playsHref, originalUrl }: ReelDoneProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  usePauseWhenHidden(videoRef);
  const tagline = playerTagline(reel.player);
  const clips = [...reel.clips].sort((a, b) => a.reel_start - b.reel_start);
  const videoUrl = originalUrl ? apiFileUrl(originalUrl) : reelVideoUrl(reel.reel_id);
  const showsBlurred = reel.blur_others && !originalUrl;

  function watchClip(clip: ReelClip) {
    const player = videoRef.current;
    if (!player) return;
    player.currentTime = clip.reel_start;
    player.play().catch(() => {}); // if it can't play, it still jumped there
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    player.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" });
  }

  return (
    <div className="flex flex-col gap-6">
      <section aria-labelledby="reel-player-name" className="flex flex-col gap-3">
        <div>
          <h2 id="reel-player-name" className="text-2xl font-bold tracking-tight break-words text-slate-900">
            {reel.player.name}
          </h2>
          {tagline && <p className="text-slate-600">{tagline}</p>}
        </div>
        <video
          ref={videoRef}
          src={videoUrl}
          poster={originalUrl ? undefined : reelThumbUrl(reel.reel_id)} // (the public still is blurred, this video isn't)
          controls
          playsInline // phones play it inside the page instead of jumping to full screen
          preload="metadata"
          className="block max-h-[70vh] w-full rounded-xl bg-black shadow-sm"
          style={{ aspectRatio: `${reel.width} / ${reel.height}` }}
        >
          Your browser can&apos;t play this video.
        </video>
        {originalUrl && <OwnerBlurNote sharpShares={reel.sharp_shares ?? []} />}
        {showsBlurred && <VisitorBlurNote name={reel.player.name} />}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          {/* ?download=1: the API tells the browser to save the file (the page and the API are on
              different addresses, so the browser ignores the link's own `download` attribute). */}
          <a href={`${videoUrl}?download=1`} download className={primaryButton}>
            {showsBlurred ? "Download the blurred copy (MP4)" : "Download the reel (MP4)"}
          </a>
          <p className="text-sm text-slate-600">
            {reel.duration !== null && `${formatClockTenths(reel.duration)} · `}
            {clips.length} {clips.length === 1 ? "clip" : "clips"} · made {formatMadeAt(reel.created_at)}
          </p>
        </div>
      </section>

      <ShortLink shortUrl={reel.short_url} reelId={reel.reel_id} blurred={reel.blur_others} />

      <section aria-labelledby="clips-heading" className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <div>
          <h2 id="clips-heading" className="font-semibold text-slate-900">
            Where every clip comes from
          </h2>
          <p className="text-sm text-slate-600">
            {showsBlurred
              ? "Each clip was cut from the original game film, then blurred for this page."
              : "Each clip is an exact cut of the original game film."}{" "}
            Here is the moment of the full game each one shows.
          </p>
        </div>
        <ol className="flex flex-col divide-y divide-slate-100">
          {reel.title_card_seconds > 0 && (
            <li className="py-2 text-sm text-slate-600">
              Title card · {formatClockTenths(0)}–{formatClockTenths(reel.title_card_seconds)} in the reel
            </li>
          )}
          {clips.map((clip, index) => (
            <li key={`${clip.index}-${clip.reel_start}`} className="flex flex-wrap items-center justify-between gap-2 py-2">
              <div>
                <p className="font-medium text-slate-900">
                  Clip {index + 1} – from {formatClockTenths(clip.source_start)} to{" "}
                  {formatClockTenths(clip.source_end)} of the full game
                </p>
                <p className="text-sm text-slate-600">
                  At {formatClockTenths(clip.reel_start)}–{formatClockTenths(clip.reel_end)} in the reel
                </p>
              </div>
              <button
                type="button"
                className={`${secondaryButton} px-3 py-1.5`}
                onClick={() => watchClip(clip)}
                aria-label={`Watch clip ${index + 1} in the reel`}
              >
                Watch
              </button>
            </li>
          ))}
        </ol>
      </section>

      {playsHref && (
        <Link href={playsHref} className={`${secondaryButton} w-fit`}>
          Back to your plays
        </Link>
      )}
    </div>
  );
}

type CopyState = "idle" | "copied" | "failed";

/** The short verify link, with a Copy button and a way to open the public page yourself. */
function ShortLink({ shortUrl, reelId, blurred }: { shortUrl: string; reelId: string; blurred: boolean }) {
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [copy, setCopy] = useState<CopyState>("idle");

  // "Copied" goes back to "Copy" after a moment, so pressing it again still gives feedback.
  useEffect(() => {
    if (copy !== "copied") return;
    const timer = window.setTimeout(() => setCopy("idle"), 2500);
    return () => window.clearTimeout(timer);
  }, [copy]);

  async function copyLink() {
    try {
      await navigator.clipboard.writeText(shortUrl);
      setCopy("copied");
    } catch {
      // Some browsers block the clipboard. Select the text so Ctrl+C / Cmd+C works instead.
      inputRef.current?.select();
      setCopy("failed");
    }
  }

  return (
    <section aria-labelledby={`${inputId}-heading`} className="flex flex-col gap-2 rounded-xl border border-emerald-200 bg-emerald-50 p-4">
      <h2 id={`${inputId}-heading`} className="font-semibold text-emerald-950">
        Your verify link
      </h2>
      <p className="text-sm text-emerald-900/80">
        It&apos;s on every clip&apos;s &ldquo;Verified by ClipIt&rdquo; badge too. Share it with your reel so a
        recruiter can check each clip against the full game.
      </p>
      <div className="flex flex-col gap-2 sm:flex-row">
        <label htmlFor={inputId} className="sr-only">
          Verify link
        </label>
        <input
          ref={inputRef}
          id={inputId}
          type="text"
          readOnly
          value={shortUrl}
          onFocus={(event) => event.currentTarget.select()}
          className="min-w-0 flex-1 rounded-lg border border-emerald-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 focus-visible:ring-4 focus-visible:ring-emerald-200 focus-visible:outline-none"
        />
        <button type="button" className={`${primaryButton} shrink-0`} onClick={copyLink}>
          {copy === "copied" ? "Copied" : "Copy link"}
        </button>
      </div>
      <p role="status" className="text-sm text-emerald-900">
        {copy === "copied" && "Link copied."}
        {copy === "failed" && "Couldn't copy automatically. The link is selected, so press Ctrl+C (or Cmd+C)."}
      </p>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <Link href={`/v/${encodeURIComponent(reelId)}`} className={`${secondaryButton} w-fit`}>
          Open the public verify page
        </Link>
        {blurred && <p className="text-sm text-emerald-900">Watch it before you share it: is the right player sharp?</p>}
      </div>
    </section>
  );
}
