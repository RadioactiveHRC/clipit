"use client";

import { useEffect, useId, useRef, useState } from "react";
import { formatClockTenths } from "@/lib/format";
import { useClipWindow } from "@/lib/useClipWindow";
import { usePauseWhenHidden } from "@/lib/usePauseWhenHidden";
import { apiFileUrl, type VerifyClip } from "@/lib/verifyApi";
import { primaryButton } from "@/components/buttonStyles";

type ClipCompareProps = {
  clip: VerifyClip;
  number: number; // 1 = the first clip, for people (clip.index starts at 0)
  reelUrl: string; // the whole reel; we only play this clip's part of it
  width: number; // the reel's size, so both players get the right shape before they load
  height: number;
  signed: boolean; // false when the signature is broken: then the times are only a claim
  blurred: boolean; // both videos are copies in which everybody but the athlete is blurred
};

/** Move a video to time t and wait until the picture there is ready (or give up after 3 s). */
function seekTo(video: HTMLVideoElement, t: number): Promise<void> {
  return new Promise((resolve) => {
    const finish = () => {
      window.clearTimeout(timer);
      video.removeEventListener("seeked", finish);
      resolve();
    };
    const timer = window.setTimeout(finish, 3000);
    video.addEventListener("seeked", finish);
    video.currentTime = t;
  });
}

/** Start a video. If the browser blocks sound without a fresh click, start it muted instead. */
async function start(video: HTMLVideoElement): Promise<void> {
  try {
    await video.play();
  } catch (err) {
    if (err instanceof DOMException && err.name === "NotAllowedError") {
      video.muted = true;
      await video.play().catch(() => {});
    }
  }
}

/**
 * One clip from the reel next to the same moment cut from the full game film.
 * Side by side on wide screens, stacked on phones. "Play both" starts them together.
 */
export function ClipCompare({ clip, number, reelUrl, width, height, signed, blurred }: ClipCompareProps) {
  const reelRef = useRef<HTMLVideoElement>(null);
  const sourceRef = useRef<HTMLVideoElement>(null);
  usePauseWhenHidden(reelRef);
  usePauseWhenHidden(sourceRef);
  useClipWindow(reelRef, clip.reel_start, clip.reel_end);
  const [playing, setPlaying] = useState({ reel: false, source: false });
  const [starting, setStarting] = useState(false);
  const shown = useRef(0); // goes up each time Next hides this page, so a "Play both" in progress gives up
  const titleId = useId();

  // Follow both players' play/pause, including presses on their own controls, so the button is right.
  useEffect(() => {
    const pairs = [
      [reelRef.current, "reel"],
      [sourceRef.current, "source"],
    ] as const;
    const cleanups = pairs.map(([video, which]) => {
      if (!video) return () => {};
      const onPlay = () => setPlaying((p) => ({ ...p, [which]: true }));
      const onStop = () => setPlaying((p) => ({ ...p, [which]: false }));
      video.addEventListener("play", onPlay);
      video.addEventListener("pause", onStop);
      video.addEventListener("ended", onStop);
      return () => {
        video.removeEventListener("play", onPlay);
        video.removeEventListener("pause", onStop);
        video.removeEventListener("ended", onStop);
      };
    });
    return () => {
      cleanups.forEach((cleanup) => cleanup());
      // This runs when Next hides the page (usePauseWhenHidden pauses both videos then). Their "pause"
      // events arrive after we stopped listening, so reset the button here, or it would still say
      // "Pause both" when you come back.
      shown.current += 1;
      setPlaying({ reel: false, source: false });
      setStarting(false);
    };
  }, []);

  const anyPlaying = playing.reel || playing.source;
  const range = `${formatClockTenths(clip.source_start)}–${formatClockTenths(clip.source_end)}`;

  async function playBoth() {
    const reel = reelRef.current;
    const source = sourceRef.current;
    if (!reel || !source || starting) return;
    reel.pause();
    source.pause();
    if (anyPlaying) return; // the button said "Pause both"

    setStarting(true);
    const visit = shown.current;
    // Line both up at the clip's first frame BEFORE pressing play, so they stay in step.
    await Promise.all([seekTo(reel, clip.reel_start), seekTo(source, 0)]);
    if (shown.current !== visit) return; // the page was hidden meanwhile: don't play sound in the background
    // Both have the same sound. Playing it twice, a split second apart, sounds like an echo.
    source.muted = true;
    await Promise.all([start(reel), start(source)]);
    setStarting(false);
  }

  const copy = blurred ? " (blurred copy)" : "";
  const videoStyle = { aspectRatio: `${width} / ${height}` };
  const videoClass = "block w-full rounded-lg bg-black";

  return (
    <article aria-labelledby={titleId} className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <header className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h3 id={titleId} className="text-lg font-bold text-slate-900">
          Clip {number}
        </h3>
        <p className={`text-sm font-medium ${signed ? "text-emerald-800" : "text-red-800"}`}>
          {signed ? (
            <>
              <span aria-hidden="true" className="mr-1.5">✅</span>Matches the full game at {range}
            </>
          ) : (
            <>
              <span aria-hidden="true" className="mr-1.5">❌</span>Claims to be from the full game at {range} (not verified)
            </>
          )}
        </p>
      </header>

      <div className="grid gap-3 sm:grid-cols-2">
        <figure className="flex min-w-0 flex-col gap-1.5">
          <figcaption className="text-sm font-semibold text-slate-700">
            In the reel{copy}{" "}
            <span className="font-normal text-slate-500">
              · {formatClockTenths(clip.reel_start)}–{formatClockTenths(clip.reel_end)}
            </span>
          </figcaption>
          {/* The whole reel file; useClipWindow keeps it between this clip's start and end. */}
          <video
            ref={reelRef}
            src={reelUrl}
            controls
            playsInline
            preload="metadata"
            className={videoClass}
            style={videoStyle}
            aria-label={`Clip ${number} as it appears in the reel${copy}`}
          >
            Your browser can&apos;t play this video.
          </video>
        </figure>
        <figure className="flex min-w-0 flex-col gap-1.5">
          <figcaption className="text-sm font-semibold text-slate-700">In the full game film{copy}</figcaption>
          <video
            ref={sourceRef}
            src={apiFileUrl(clip.source_video_url)}
            controls
            playsInline
            preload="metadata"
            className={videoClass}
            style={videoStyle}
            aria-label={`The same moment in the full game film${copy}, ${range}`}
          >
            Your browser can&apos;t play this video.
          </video>
        </figure>
      </div>

      <button
        type="button"
        onClick={() => void playBoth()}
        aria-disabled={starting}
        className={`${primaryButton} w-fit aria-disabled:cursor-wait aria-disabled:opacity-60`}
      >
        {anyPlaying ? "Pause both" : starting ? "Starting…" : "Play both"}
      </button>
    </article>
  );
}
