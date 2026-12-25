import type { CheckPhase } from "@/lib/useReelCheck";

/** The progress bar while uploading and checking, or the error if it failed. */
export function CheckProgress({ phase }: { phase: CheckPhase }) {
  if (phase.kind === "error") {
    return (
      <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800">
        {phase.message}
      </p>
    );
  }
  if (phase.kind !== "uploading" && phase.kind !== "checking") return null;

  const percent = phase.kind === "uploading" ? phase.percent : 100;
  return (
    <div className="flex flex-col gap-2">
      <div
        role="progressbar"
        aria-label="Upload progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        className="h-3 overflow-hidden rounded-full bg-slate-100"
      >
        <div
          className={`h-full rounded-full bg-emerald-500 transition-[width] ${phase.kind === "checking" ? "animate-pulse" : ""}`}
          style={{ width: `${percent}%` }}
        />
      </div>
      <p className="text-sm text-slate-700">
        {phase.kind === "uploading"
          ? `Uploading… ${percent}%`
          : "Checking… fingerprinting every frame and comparing it with the signed record"}
      </p>
    </div>
  );
}
