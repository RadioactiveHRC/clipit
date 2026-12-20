import { useEffect, useEffectEvent, useState } from "react";
import { describeError, getJob, isJobActive, isNotFound, type Job } from "@/lib/api";

// How often we ask the server about a running job. Once a second feels live without
// spamming a laptop that is busy running the AI model.
const POLL_MS = 1000;

/**
 * While `job` is queued or running, ask the server how it's going about once a second and
 * pass each answer to onUpdate. It stops by itself when the job finishes or fails, and when
 * the page closes (the cleanup clears the timer).
 *
 * Returns a message while the server isn't answering. We keep trying anyway, because a
 * busy laptop sometimes misses one check.
 */
export function useJobPolling(videoId: string, job: Job | null, onUpdate: (next: Job) => void): string | null {
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [failedChecks, setFailedChecks] = useState(0); // bumping this schedules another check
  // useEffectEvent always calls the newest onUpdate without restarting the timer.
  const report = useEffectEvent(onUpdate);

  useEffect(() => {
    if (!job || !isJobActive(job)) return;
    let cancelled = false;
    // One check at a time: each new answer changes `job`, which runs this effect again.
    const timer = window.setTimeout(async () => {
      try {
        const next = await getJob(videoId, job.name);
        if (cancelled) return;
        setConnectionError(null);
        report(next);
      } catch (err) {
        if (cancelled) return;
        if (isNotFound(err)) {
          // The server forgot the job (its storage was cleared). Show it as failed so "Try again" appears.
          report({ ...job, status: "error", error: "The server lost this job. Please start it again." });
          return;
        }
        setConnectionError(describeError(err));
        setFailedChecks((n) => n + 1);
      }
    }, POLL_MS);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [videoId, job, failedChecks]);

  return job && isJobActive(job) ? connectionError : null;
}
