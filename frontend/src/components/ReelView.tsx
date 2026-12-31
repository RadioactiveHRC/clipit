"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { describeError, getReel, isNotFound, isValidReelId, type Job, type PublicReel } from "@/lib/api";
import { useFilmOf, useOriginalOf } from "@/lib/myReels";
import { useReelPolling } from "@/lib/useReelPolling";
import { JobProgress } from "@/components/JobProgress";
import { ReelDone } from "@/components/ReelDone";
import { primaryButton, secondaryButton } from "@/components/buttonStyles";

/** Grey placeholder shaped like the video, shown while the page loads. */
export function ReelSkeleton() {
  return (
    <div role="status" className="flex flex-col gap-3">
      <div className="aspect-video w-full animate-pulse rounded-xl bg-slate-200" />
      <p className="text-sm text-slate-600">Loading your reel…</p>
    </div>
  );
}

/** JobProgress draws a progress bar for a Job, so describe the rendering reel as one. */
function renderingJob(reel: PublicReel): Job {
  return {
    name: "reel",
    status: reel.waiting ? "queued" : "running",
    progress: reel.progress,
    message: "",
    eta_seconds: null,
    started_at: reel.created_at,
    finished_at: null,
    error: null,
  };
}

type LoadError = { notFound: boolean; message: string };

/** The page of one reel: its progress while it's being made, then the video and its verify link. */
export default function ReelView({ reelId }: { reelId: string }) {
  // Check the id's shape before asking the server, so a mistyped link gets a clear answer.
  const validId = isValidReelId(reelId);
  const [reel, setReel] = useState<PublicReel | null>(null);
  const [loadError, setLoadError] = useState<LoadError | null>(null);
  const connectionError = useReelPolling(reel, setReel);
  const videoId = useFilmOf(reelId); // only the owner's browser knows these two
  const originalUrl = useOriginalOf(reelId);

  useEffect(() => {
    if (!validId) return;
    let cancelled = false;
    getReel(reelId).then(
      (found) => {
        if (cancelled) return;
        setReel(found);
        setLoadError(null); // the page may be back from being hidden, with an old error on it
      },
      (err) => {
        if (!cancelled) setLoadError({ notFound: isNotFound(err), message: describeError(err) });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [reelId, validId]);

  if (!validId || loadError?.notFound) {
    return (
      <section role="alert" className="flex flex-col items-start gap-3 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-xl font-bold tracking-tight text-slate-900">We couldn&apos;t find that reel</h2>
        <p className="text-slate-600">Check the link. If it&apos;s yours, you can make a new reel from your plays.</p>
        <Link href="/upload" className={primaryButton}>
          Upload game film
        </Link>
      </section>
    );
  }

  if (loadError) {
    return (
      <section role="alert" className="flex flex-col items-start gap-3 rounded-2xl border border-red-200 bg-red-50 p-6 text-red-900">
        <h2 className="text-xl font-bold tracking-tight">We couldn&apos;t load this reel</h2>
        <p>{loadError.message}</p>
        <button type="button" className={secondaryButton} onClick={() => window.location.reload()}>
          Try again
        </button>
      </section>
    );
  }

  if (!reel) return <ReelSkeleton />;

  const playsHref = videoId ? `/videos/${encodeURIComponent(videoId)}/plays` : null;

  if (reel.status === "error") {
    return (
      <section role="alert" className="flex flex-col items-start gap-3 rounded-2xl border border-red-200 bg-red-50 p-6 text-red-900">
        <h2 className="text-xl font-bold tracking-tight">This reel didn&apos;t finish</h2>
        <p>{reel.error || "Something went wrong while making it."}</p>
        <p className="text-sm">Your kept plays are still saved. Go back and press &ldquo;Make my reel&rdquo; again.</p>
        {playsHref && (
          <Link href={playsHref} className={primaryButton}>
            Back to your plays
          </Link>
        )}
      </section>
    );
  }

  if (reel.status === "rendering") {
    return (
      <section aria-labelledby="rendering-heading" className="flex flex-col gap-4 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div>
          <h2 id="rendering-heading" className="text-xl font-bold tracking-tight break-words text-slate-900">
            Making {reel.player.name}&apos;s reel
          </h2>
          <p className="text-slate-600">
            Cutting each clip from the original film, adding the &ldquo;Verified by ClipIt&rdquo; badge, and joining
            them after your title card.{reel.blur_others && " Blurring everybody else for the public page takes the longest."}{" "}
            You can leave this page: the reel keeps going.
          </p>
        </div>
        <JobProgress job={renderingJob(reel)} label="Making your reel" connectionError={connectionError} />
        {playsHref && (
          <Link href={playsHref} className={`${secondaryButton} w-fit`}>
            Back to your plays
          </Link>
        )}
      </section>
    );
  }

  return <ReelDone reel={reel} playsHref={playsHref} originalUrl={reel.blur_others ? originalUrl : null} />;
}
