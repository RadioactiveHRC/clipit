import type { Job } from "@/lib/api";
import { formatEta } from "@/lib/format";

type JobProgressProps = {
  job: Job;
  label: string; // what the job is doing, e.g. "Tracking"
  connectionError?: string | null; // set while the server isn't answering our checks
};

/** A progress bar for a background job: percent, time left, and the server's latest message. */
export function JobProgress({ job, label, connectionError }: JobProgressProps) {
  const percent = Math.round(Math.min(Math.max(job.progress, 0), 1) * 100);
  // "queued" means another job is using the computer; ours starts when that one finishes.
  const queued = job.status === "queued";
  const headline = queued ? "Waiting for the computer to be free…" : `${label}… ${percent}%`;

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <p className="font-semibold text-slate-900">{headline}</p>
        {!queued && job.eta_seconds !== null && (
          <p className="font-mono text-sm text-slate-600">about {formatEta(job.eta_seconds)} left</p>
        )}
      </div>
      <div
        role="progressbar"
        aria-label={`${label} progress`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        aria-valuetext={queued ? "Waiting to start" : `${percent}%`}
        className="h-3 overflow-hidden rounded-full bg-slate-100"
      >
        <div
          className={`h-full rounded-full transition-[width] duration-700 ${
            queued ? "animate-pulse bg-emerald-200" : "bg-emerald-500"
          }`}
          style={{ width: queued ? "100%" : `${percent}%` }}
        />
      </div>
      {job.message && <p className="text-sm text-slate-600">{job.message}</p>}
      {connectionError && (
        <p role="status" className="text-sm text-amber-800">
          The server isn&apos;t answering right now. Still trying… ({connectionError})
        </p>
      )}
    </div>
  );
}
