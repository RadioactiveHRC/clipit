"use client";

import { useEffect, useRef, useState } from "react";
import { debugVideoUrl, describeError, getJob, isJobActive, isNotFound, startDebugVideo, type Job } from "@/lib/api";
import { useJobPolling } from "@/lib/useJobPolling";
import { usePauseWhenHidden } from "@/lib/usePauseWhenHidden";
import { JobProgress } from "@/components/JobProgress";
import { secondaryButton } from "@/components/buttonStyles";

/**
 * Renders the tracking into a real video file (640 px wide, boxes burned in), so anyone can
 * check frame by frame what the tracker saw, without this website.
 */
export function DebugVideoPanel({ videoId }: { videoId: string }) {
  const [job, setJob] = useState<Job | null>(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const connectionError = useJobPolling(videoId, job, setJob);

  // On first load (and after every fix, which re-creates this panel), find out whether a debug video
  // for the current track exists, or is rendering now.
  useEffect(() => {
    let cancelled = false;
    getJob(videoId, "debug").then(
      (existing) => {
        if (!cancelled) setJob(existing);
      },
      (err) => {
        if (cancelled) return;
        if (isNotFound(err)) setJob(null); // never rendered, or cleared because you picked another player
        else setError(describeError(err));
      },
    );
    return () => {
      cancelled = true;
    };
  }, [videoId]);

  async function render() {
    setStarting(true);
    setError(null);
    try {
      setJob(await startDebugVideo(videoId));
    } catch (err) {
      setError(describeError(err));
    } finally {
      setStarting(false);
    }
  }

  const running = job !== null && isJobActive(job);
  const done = job?.status === "done";

  return (
    <section aria-labelledby="debug-heading" className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="max-w-xl">
          <h2 id="debug-heading" className="font-semibold text-slate-900">
            Debug video
          </h2>
          <p className="text-sm text-slate-600">
            A copy of the game with the tracking drawn in: you in a green box (orange when found again), everyone
            else in gray. Handy for showing exactly what the tracker saw.
          </p>
        </div>
        <button type="button" className={secondaryButton} disabled={starting || running} onClick={render}>
          {running ? "Rendering…" : starting ? "Starting…" : done ? "Render again" : "Render debug video"}
        </button>
      </div>

      {running && job && <JobProgress job={job} label="Rendering" connectionError={connectionError} />}

      {done && job && (
        <div className="flex flex-col gap-2">
          {/* finished_at changes after every render, so the browser never shows an old copy. */}
          <DebugVideo key={job.finished_at} src={debugVideoUrl(videoId, job.finished_at)} />
          <a
            href={debugVideoUrl(videoId, job.finished_at)}
            download="clipit-debug.mp4"
            className="w-fit rounded text-sm font-semibold text-emerald-700 underline underline-offset-2 hover:text-emerald-800 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
          >
            Download the debug video (MP4)
          </a>
          <p className="text-xs text-slate-500">
            Fixing the track clears this video, because it would show the old track. Render it again after a fix.
          </p>
        </div>
      )}

      {job?.status === "error" && (
        <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800">
          The debug video didn&apos;t finish. {job.error || job.message}
        </p>
      )}
      {error && (
        <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800">
          {error}
        </p>
      )}
    </section>
  );
}

/** The rendered debug video. Its own component so it can pause itself when the page is hidden. */
function DebugVideo({ src }: { src: string }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  usePauseWhenHidden(videoRef);
  return (
    <video ref={videoRef} src={src} controls playsInline preload="metadata" className="w-full rounded-lg bg-black">
      Your browser can&apos;t play this video.
    </video>
  );
}
