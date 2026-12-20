"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import {
  describeError,
  getJob,
  getTrack,
  getVideo,
  isJobActive,
  isNotFound,
  startTracking,
  type Job,
  type Track,
  type VideoMeta,
} from "@/lib/api";
import { useJobPolling } from "@/lib/useJobPolling";
import { JobProgress } from "@/components/JobProgress";
import { TrackResults } from "@/components/TrackResults";
import { VideoFacts } from "@/components/VideoFacts";
import { primaryButton, secondaryButton } from "@/components/buttonStyles";

// What the page is showing. One value, so we can never show two states at once.
type Phase =
  | { kind: "loading" }
  | { kind: "not-started" } // no tracking job yet
  | { kind: "working"; job: Job } // the slow detection pass is running
  | { kind: "failed"; message: string }
  | { kind: "ready"; track: Track };

/** Turn "404 not found" into null, so "not made yet" isn't treated as an error. */
async function unlessMissing<T>(promise: Promise<T>): Promise<T | null> {
  try {
    return await promise;
  } catch (err) {
    if (isNotFound(err)) return null;
    throw err;
  }
}

/** Grey placeholder shaped like the video, shown while the page loads. */
export function TrackSkeleton() {
  return (
    <div role="status" className="flex flex-col gap-3">
      <div className="aspect-video w-full animate-pulse rounded-xl bg-slate-200" />
      <p className="text-sm text-slate-600">Loading your track…</p>
    </div>
  );
}

export default function TrackView() {
  const { id: videoId } = useParams<{ id: string }>();
  const [video, setVideo] = useState<VideoMeta | null>(null);
  const [fatalError, setFatalError] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>({ kind: "loading" });
  const [starting, setStarting] = useState(false);

  /** Show whatever a job report means: still going, failed, or done (then load the track). */
  const showJob = useCallback(
    async (job: Job) => {
      if (isJobActive(job)) {
        setPhase({ kind: "working", job });
        return;
      }
      if (job.status === "error") {
        setPhase({ kind: "failed", message: job.error || job.message || "Tracking stopped with an error." });
        return;
      }
      try {
        setPhase({ kind: "ready", track: await getTrack(videoId) });
      } catch (err) {
        setPhase({ kind: "failed", message: describeError(err) });
      }
    },
    [videoId],
  );

  // While the job runs, ask about it every second. Polling stops on its own when it's done.
  const runningJob = phase.kind === "working" ? phase.job : null;
  const connectionError = useJobPolling(videoId, runningJob, (next) => void showJob(next));

  // On first load, ask for the video, the job, and the track all at once, then decide what to show.
  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const [meta, job, track] = await Promise.all([
          getVideo(videoId),
          unlessMissing(getJob(videoId, "track")),
          unlessMissing(getTrack(videoId)),
        ]);
        if (cancelled) return;
        setVideo(meta);
        // A running job wins over an old track: it's about to replace it.
        if (job && isJobActive(job)) setPhase({ kind: "working", job });
        else if (track) setPhase({ kind: "ready", track });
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

  async function begin() {
    setStarting(true);
    try {
      await showJob(await startTracking(videoId));
    } catch (err) {
      setPhase({ kind: "failed", message: describeError(err) });
    } finally {
      setStarting(false);
    }
  }

  const selectHref = `/videos/${encodeURIComponent(videoId)}/select`;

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

  if (!video || phase.kind === "loading") return <TrackSkeleton />;

  return (
    <div className="flex flex-col gap-6">
      <VideoFacts video={video} />

      {phase.kind === "not-started" && (
        <section className="flex flex-col items-start gap-3 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-xl font-bold tracking-tight text-slate-900">Tracking hasn&apos;t started yet</h2>
          <p className="text-slate-600">
            ClipIt will watch the whole game once to find every player, then follow the one you picked.
          </p>
          <div className="flex flex-wrap gap-3">
            <button type="button" className={`${primaryButton} px-6 py-3 text-base`} disabled={starting} onClick={begin}>
              {starting ? "Starting…" : "Start tracking"}
            </button>
            <Link href={selectHref} className={secondaryButton}>
              Pick your player
            </Link>
          </div>
        </section>
      )}

      {phase.kind === "working" && (
        <section
          aria-labelledby="working-heading"
          className="flex flex-col gap-4 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
        >
          <div>
            <h2 id="working-heading" className="text-xl font-bold tracking-tight text-slate-900">
              Following you through the game
            </h2>
            <p className="text-slate-600">
              The AI looks at about 10 frames per second of the whole game on this computer&apos;s CPU, so a long game
              takes a few minutes. You only wait once: fixes later are instant.
            </p>
          </div>
          <JobProgress job={phase.job} label="Tracking" connectionError={connectionError} />
        </section>
      )}

      {phase.kind === "failed" && (
        <section role="alert" className="flex flex-col items-start gap-3 rounded-2xl border border-red-200 bg-red-50 p-6 text-red-900">
          <h2 className="text-xl font-bold tracking-tight">Tracking didn&apos;t finish</h2>
          <p>{phase.message}</p>
          <div className="flex flex-wrap gap-3">
            <button type="button" className={primaryButton} disabled={starting} onClick={begin}>
              {starting ? "Starting…" : "Try again"}
            </button>
            <Link href={selectHref} className={secondaryButton}>
              Pick your player again
            </Link>
          </div>
        </section>
      )}

      {phase.kind === "ready" && (
        <TrackResults
          videoId={videoId}
          video={video}
          track={phase.track}
          onTrackChange={(track) => setPhase({ kind: "ready", track })}
        />
      )}
    </div>
  );
}
