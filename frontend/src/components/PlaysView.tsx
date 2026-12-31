"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import {
  describeError,
  getJob,
  getPlays,
  getTrack,
  getVideo,
  isConflict,
  isJobActive,
  startPlays,
  unlessMissing,
  type Job,
  type Plays,
  type Track,
  type VideoMeta,
} from "@/lib/api";
import { useJobPolling } from "@/lib/useJobPolling";
import { JobProgress } from "@/components/JobProgress";
import { PlaysResults } from "@/components/PlaysResults";
import { primaryButton, secondaryButton } from "@/components/buttonStyles";

// What the page is showing. One value, so we can never show two states at once.
type Phase =
  | { kind: "loading" }
  | { kind: "no-track" } // you have to follow your player before we can find plays
  | { kind: "not-started" } // tracked, but "find plays" was never run
  | { kind: "working"; job: Job }
  | { kind: "failed"; message: string }
  | { kind: "ready"; plays: Plays; track: Track };

/** Grey placeholder shaped like the video, shown while the page loads. */
export function PlaysSkeleton() {
  return (
    <div role="status" className="flex flex-col gap-3">
      <div className="aspect-video w-full animate-pulse rounded-xl bg-slate-200" />
      <div className="h-40 w-full animate-pulse rounded-xl bg-slate-200" />
      <p className="text-sm text-slate-600">Loading your plays…</p>
    </div>
  );
}

export default function PlaysView({ videoId }: { videoId: string }) {
  const [video, setVideo] = useState<VideoMeta | null>(null);
  const [fatalError, setFatalError] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>({ kind: "loading" });
  const [starting, setStarting] = useState(false);

  /** Show whatever a job report means: still going, failed, or done (then load the plays). */
  const showJob = useCallback(
    async (job: Job) => {
      if (isJobActive(job)) {
        setPhase({ kind: "working", job });
        return;
      }
      if (job.status === "error") {
        setPhase({ kind: "failed", message: job.error || job.message || "Finding plays stopped with an error." });
        return;
      }
      try {
        // Load the track again too: it's drawn on the preview, and it may have been fixed since.
        const [plays, track] = await Promise.all([getPlays(videoId), getTrack(videoId)]);
        setPhase({ kind: "ready", plays, track });
      } catch (err) {
        setPhase({ kind: "failed", message: describeError(err) });
      }
    },
    [videoId],
  );

  // While the job runs, ask about it every second. Polling stops on its own when it's done.
  const runningJob = phase.kind === "working" ? phase.job : null;
  const connectionError = useJobPolling(videoId, runningJob, (next) => void showJob(next));

  // On first load, ask for everything at once, then decide what to show.
  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const [meta, track, job, plays] = await Promise.all([
          getVideo(videoId),
          unlessMissing(getTrack(videoId)),
          unlessMissing(getJob(videoId, "plays")),
          unlessMissing(getPlays(videoId)),
        ]);
        if (cancelled) return;
        setVideo(meta);
        setFatalError(null); // the page may be back from being hidden, with an old error on it
        // A running job wins over old plays: it's about to replace them.
        if (job && isJobActive(job)) setPhase({ kind: "working", job });
        else if (!track) setPhase({ kind: "no-track" });
        else if (plays) setPhase({ kind: "ready", plays, track });
        else if (job?.status === "error") setPhase({ kind: "failed", message: job.error || job.message });
        else setPhase({ kind: "not-started" });
      } catch (err) {
        if (!cancelled) setFatalError(describeError(err));
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, [videoId]);

  async function findPlays() {
    setStarting(true);
    try {
      await showJob(await startPlays(videoId));
    } catch (err) {
      // 409: plays are already being found (maybe from another tab). Show that job instead.
      const job = isConflict(err) ? await unlessMissing(getJob(videoId, "plays")).catch(() => null) : null;
      if (job) await showJob(job);
      else setPhase({ kind: "failed", message: describeError(err) });
    } finally {
      setStarting(false);
    }
  }

  const trackHref = `/videos/${encodeURIComponent(videoId)}/track`;

  if (fatalError) {
    return (
      <div role="alert" className="flex flex-col gap-3 rounded-xl border border-red-200 bg-red-50 p-5 text-red-900">
        <h2 className="text-lg font-semibold">We couldn&apos;t open this video.</h2>
        <p>{fatalError}</p>
        <div className="flex flex-wrap gap-3">
          <button type="button" className={secondaryButton} onClick={() => window.location.reload()}>
            Try again
          </button>
          <Link href="/upload" className={primaryButton}>
            Upload a video
          </Link>
        </div>
      </div>
    );
  }

  if (!video || phase.kind === "loading") return <PlaysSkeleton />;

  if (phase.kind === "ready") {
    return (
      // The key gives new plays a fresh list. Next keeps this page while you fix the track, and an old list
      // with the new plays' time would make a reel of other moments than the ones on screen.
      <PlaysResults
        key={phase.plays.created_at}
        videoId={videoId}
        video={video}
        track={phase.track}
        initial={phase.plays}
        finding={starting}
        onFindAgain={findPlays}
      />
    );
  }

  return (
    <div className="flex flex-col gap-6">
      {phase.kind === "no-track" && (
        <section className="flex flex-col items-start gap-3 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-xl font-bold tracking-tight text-slate-900">Follow your player first</h2>
          <p className="text-slate-600">
            ClipIt finds plays by watching how you move, so it needs to know where you are in every second of the
            game. Track your player, check the green box, then come back.
          </p>
          <Link href={trackHref} className={primaryButton}>
            Go to tracking
          </Link>
        </section>
      )}

      {phase.kind === "not-started" && (
        <section className="flex flex-col items-start gap-3 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-xl font-bold tracking-tight text-slate-900">Ready to find your plays</h2>
          <p className="text-slate-600">
            ClipIt scores every second of the game by how fast you move, whether the ball is near you, and how loud
            the crowd gets. Then it picks your best moments as 4 to 10 second clips.
          </p>
          <div className="flex flex-wrap gap-3">
            <button type="button" className={`${primaryButton} px-6 py-3 text-base`} disabled={starting} onClick={findPlays}>
              {starting ? "Starting…" : "Find my plays"}
            </button>
            <Link href={trackHref} className={secondaryButton}>
              Back to your track
            </Link>
          </div>
        </section>
      )}

      {phase.kind === "working" && (
        <section aria-labelledby="working-heading" className="flex flex-col gap-4 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div>
            <h2 id="working-heading" className="text-xl font-bold tracking-tight text-slate-900">
              Finding your plays
            </h2>
            <p className="text-slate-600">
              Measuring your speed, checking where the ball is, and listening for the crowd, one second at a time.
              This only takes a few seconds, because tracking already did the slow part.
            </p>
          </div>
          <JobProgress job={phase.job} label="Finding plays" connectionError={connectionError} />
        </section>
      )}

      {phase.kind === "failed" && (
        <section role="alert" className="flex flex-col items-start gap-3 rounded-2xl border border-red-200 bg-red-50 p-6 text-red-900">
          <h2 className="text-xl font-bold tracking-tight">Finding plays didn&apos;t finish</h2>
          <p>{phase.message}</p>
          <div className="flex flex-wrap gap-3">
            <button type="button" className={primaryButton} disabled={starting} onClick={findPlays}>
              {starting ? "Starting…" : "Try again"}
            </button>
            <Link href={trackHref} className={secondaryButton}>
              Back to your track
            </Link>
          </div>
        </section>
      )}
    </div>
  );
}
