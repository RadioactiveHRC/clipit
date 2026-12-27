"use client";

import { useRouter } from "next/navigation";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  ApiError,
  DEFAULT_CONFIG,
  describeError,
  getConfig,
  isAbortError,
  uploadVideo,
  type UploadConfig,
} from "@/lib/api";

// One value describes what the form is doing, so we can never show two states at once.
type Phase =
  | { kind: "idle" }
  | { kind: "uploading"; percent: number }
  | { kind: "processing" } // file is sent, the server is checking it
  | { kind: "done" } // server said OK, we are moving to the next page
  | { kind: "error"; message: string };

const MB = 1024 * 1024;

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * MB) return `${(bytes / (1024 * MB)).toFixed(1)} GB`;
  if (bytes >= MB) return `${(bytes / MB).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

/** 12288 -> "12 GB", 500 -> "500 MB". */
function formatLimit(maxMb: number): string {
  if (maxMb >= 1024) return `${Number((maxMb / 1024).toFixed(1))} GB`;
  return `${maxMb} MB`;
}

/** [".mp4", ".mov"] -> "MP4 or MOV" */
function formatTypes(accepted: string[]): string {
  return accepted.map((ext) => ext.replace(".", "").toUpperCase()).join(" or ");
}

/** Check the file in the browser first, so nobody waits minutes to hear "wrong file type". */
function validateFile(file: File, config: UploadConfig): string | null {
  const name = file.name.toLowerCase();
  if (!config.accepted.some((ext) => name.endsWith(ext))) {
    return `"${file.name}" isn't a video we can read. Please choose an ${formatTypes(config.accepted)} file.`;
  }
  if (file.size === 0) return "That file is empty. Please choose another one.";
  if (file.size > config.max_upload_mb * MB) {
    const limit = formatLimit(config.max_upload_mb);
    return `That file is ${formatBytes(file.size)}. The limit is ${limit}. Upload each half of the game by itself.`;
  }
  return null;
}

export default function UploadForm() {
  const router = useRouter();
  const [config, setConfig] = useState<UploadConfig>(DEFAULT_CONFIG);
  const [apiDown, setApiDown] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [dragging, setDragging] = useState(false);
  const uploadControl = useRef<AbortController | null>(null);

  // Ask the server for its rules. If it's off, keep the defaults and warn the user.
  useEffect(() => {
    let cancelled = false;
    getConfig()
      .then((c) => {
        if (!cancelled) setConfig(c);
      })
      .catch(() => {
        if (!cancelled) setApiDown(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // If the user leaves this page mid-upload, stop sending the file.
  useEffect(() => () => uploadControl.current?.abort(), []);

  // Next keeps this page alive but hidden. When you come back, you want to upload another film (see useStarting).
  useLayoutEffect(() => () => setPhase((now) => (now.kind === "done" ? { kind: "idle" } : now)), []);

  const busy = phase.kind === "uploading" || phase.kind === "processing" || phase.kind === "done";

  async function handleFile(picked: File) {
    if (busy) return;
    setFile(picked);
    const problem = validateFile(picked, config);
    if (problem) {
      setPhase({ kind: "error", message: problem });
      return;
    }

    const control = new AbortController();
    uploadControl.current = control;
    setPhase({ kind: "uploading", percent: 0 });
    try {
      const video = await uploadVideo(
        picked,
        (percent) => setPhase(percent >= 100 ? { kind: "processing" } : { kind: "uploading", percent }),
        control.signal,
      );
      setApiDown(false);
      setPhase({ kind: "done" });
      router.push(`/videos/${encodeURIComponent(video.id)}/select`);
    } catch (err) {
      if (isAbortError(err)) {
        setFile(null);
        setPhase({ kind: "idle" });
        return;
      }
      if (err instanceof ApiError && err.status === 0) setApiDown(true);
      setPhase({ kind: "error", message: describeError(err) });
    } finally {
      uploadControl.current = null;
    }
  }

  const limitText = `${formatTypes(config.accepted)}, up to ${formatLimit(config.max_upload_mb)}`;

  return (
    <div className="flex flex-col gap-5">
      {apiDown && (
        <div role="status" className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          <p className="font-semibold">The ClipIt server isn&apos;t running.</p>
          <p>
            Start the backend with <code className="rounded bg-amber-100 px-1 font-mono">make backend</code>, then
            refresh this page.
          </p>
        </div>
      )}

      {/* The whole drop zone is a <label>, so clicking anywhere on it opens the file picker. */}
      <label
        onDragEnter={(e) => {
          e.preventDefault();
          if (!busy) setDragging(true);
        }}
        onDragOver={(e) => e.preventDefault()} // required, or the browser refuses the drop
        onDragLeave={(e) => {
          // Moving over a child element also fires dragleave; ignore those.
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const dropped = e.dataTransfer.files[0];
          if (dropped) void handleFile(dropped);
        }}
        className={[
          "flex flex-col items-center gap-3 rounded-2xl border-2 border-dashed px-6 py-12 text-center transition",
          "focus-within:ring-4 focus-within:ring-emerald-300",
          busy ? "cursor-not-allowed opacity-60" : "cursor-pointer hover:border-emerald-500 hover:bg-emerald-50/50",
          dragging ? "border-emerald-500 bg-emerald-50" : "border-slate-300 bg-white",
        ].join(" ")}
      >
        <input
          type="file"
          accept="video/mp4,video/quicktime,.mp4,.mov"
          className="sr-only"
          disabled={busy}
          onChange={(e) => {
            const picked = e.target.files?.[0];
            e.target.value = ""; // lets the user pick the same file again after an error
            if (picked) void handleFile(picked);
          }}
        />
        <svg aria-hidden="true" viewBox="0 0 24 24" className="h-10 w-10 text-emerald-600" fill="none">
          <path
            d="M12 16V4m0 0-4 4m4-4 4 4M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
        <span className="text-lg font-semibold text-slate-900">
          {dragging ? "Drop it here" : "Drag your game film here, or click to choose a file"}
        </span>
        <span className="text-sm text-slate-500">{limitText}</span>
      </label>

      {file && phase.kind !== "idle" && (
        <section aria-live="polite" className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-baseline justify-between gap-3">
            <p className="truncate font-medium text-slate-900" title={file.name}>
              {file.name}
            </p>
            <p className="shrink-0 text-sm text-slate-500">{formatBytes(file.size)}</p>
          </div>
          <UploadStatus phase={phase} onCancel={() => uploadControl.current?.abort()} />
        </section>
      )}
    </div>
  );
}

function UploadStatus({ phase, onCancel }: { phase: Phase; onCancel: () => void }) {
  if (phase.kind === "error") {
    return (
      <p role="alert" className="mt-3 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800">
        {phase.message}
      </p>
    );
  }

  const percent = phase.kind === "uploading" ? phase.percent : 100;
  const label =
    phase.kind === "uploading"
      ? `Uploading… ${percent}%`
      : phase.kind === "processing"
        ? "Processing… checking the video and computing its fingerprint"
        : "Uploaded! Opening the player picker…";

  return (
    <div className="mt-3 flex flex-col gap-2">
      <div
        role="progressbar"
        aria-label="Upload progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        className="h-3 overflow-hidden rounded-full bg-slate-100"
      >
        <div
          className={`h-full rounded-full bg-emerald-500 transition-[width] ${phase.kind === "uploading" ? "" : "animate-pulse"}`}
          style={{ width: `${percent}%` }}
        />
      </div>
      <div className="flex items-center justify-between gap-3 text-sm">
        <p className="text-slate-700">{label}</p>
        {phase.kind === "uploading" && (
          <button
            type="button"
            onClick={onCancel}
            className="rounded-md px-2 py-1 font-medium text-slate-600 hover:bg-slate-100 hover:text-slate-900 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
          >
            Cancel
          </button>
        )}
      </div>
    </div>
  );
}
