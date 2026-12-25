"use client";

import { useId, useRef, useState, type FormEvent } from "react";
import { fetchSample, type Demo, type SampleName } from "@/lib/demo";
import { useReelCheck } from "@/lib/useReelCheck";
import { CHECK_MAX_MB, checkFileProblem, reelIdFromText } from "@/lib/verifyApi";
import { CheckProgress } from "@/components/CheckProgress";
import { CheckResults } from "@/components/CheckResults";
import { SampleCopies } from "@/components/SampleCopies";
import { primaryButton, secondaryButton } from "@/components/buttonStyles";

const MB = 1024 * 1024;

function formatSize(bytes: number): string {
  return bytes >= MB ? `${(bytes / MB).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

const BAD_LINK =
  "That doesn't look like a ClipIt reel link. It ends in /v/ and 10 letters and numbers, like localhost:3000/v/abc123defg.";

/** Grey placeholder shaped like the form, shown until the page knows its ?reel= value. */
export function CheckFormSkeleton() {
  return (
    <div role="status" className="flex flex-col gap-3">
      <div className="h-44 w-full animate-pulse rounded-2xl bg-slate-200" />
      <p className="text-sm text-slate-600">Loading the checker…</p>
    </div>
  );
}

/**
 * "Check a reel": upload a video, optionally say which reel it should be, and see what matches.
 * initialReel: the reel link or id to start with (from ?reel=, "" for none).
 */
export default function CheckForm({ initialReel }: { initialReel: string }) {
  const [reelText, setReelText] = useState(initialReel);
  const [file, setFile] = useState<File | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [reelError, setReelError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const { phase, busy, headingRef, check, cancel, reset } = useReelCheck();
  const fileInput = useRef<HTMLInputElement>(null);
  const reelInput = useRef<HTMLInputElement>(null);
  const reelFieldId = useId();
  const fileErrorId = useId();
  const reelHelpId = useId();
  const reelErrorId = useId();

  function pickFile(picked: File) {
    if (busy) return;
    setFile(picked);
    setFileError(checkFileProblem(picked));
    if (phase.kind === "done" || phase.kind === "error") reset(); // old results no longer apply
  }

  function startOver() {
    setFile(null);
    setFileError(null);
    reset();
  }

  function checkSample(demo: Demo, name: SampleName) {
    if (busy) return;
    setFile(null);
    setFileError(null);
    setReelError(null);
    void check((signal) => fetchSample(name, signal), demo.reel_id);
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    reset(); // the last result is about to be out of date

    // When something needs fixing, say what and put the cursor right there.
    const fileProblem = file ? checkFileProblem(file) : "Choose the video you want to check first.";
    if (!file || fileProblem) {
      setFileError(fileProblem);
      fileInput.current?.focus();
      return;
    }
    // An empty field is fine: the server then works out which reel the video is.
    const reelId = reelText.trim() ? reelIdFromText(reelText) : null;
    if (reelText.trim() && !reelId) {
      setReelError(BAD_LINK);
      reelInput.current?.focus();
      return;
    }

    void check(file, reelId);
  }

  return (
    <div className="flex flex-col gap-6">
      <form onSubmit={submit} noValidate className="flex flex-col gap-5 rounded-2xl border border-slate-200 bg-white p-4 shadow-sm sm:p-6">
        {/* The whole drop zone is a <label>, so clicking anywhere on it opens the file picker, and
            the (visually hidden) file input inside it is what keyboard users Tab to. */}
        <label
          onDragEnter={(e) => {
            e.preventDefault();
            if (!busy) setDragging(true);
          }}
          onDragOver={(e) => e.preventDefault()} // required, or the browser refuses the drop
          onDragLeave={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false);
          }}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const dropped = e.dataTransfer.files[0];
            if (dropped) pickFile(dropped);
          }}
          className={[
            "flex flex-col items-center gap-2 rounded-xl border-2 border-dashed px-4 py-8 text-center transition",
            "focus-within:ring-4 focus-within:ring-emerald-300",
            busy ? "cursor-not-allowed opacity-60" : "cursor-pointer hover:border-emerald-500 hover:bg-emerald-50/50",
            dragging ? "border-emerald-500 bg-emerald-50" : "border-slate-300 bg-slate-50",
          ].join(" ")}
        >
          <input
            ref={fileInput}
            type="file"
            accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.m4v,.webm"
            className="sr-only"
            disabled={busy}
            aria-describedby={fileError ? fileErrorId : undefined}
            aria-invalid={fileError ? true : undefined}
            onChange={(e) => {
              const picked = e.target.files?.[0];
              e.target.value = ""; // lets the user pick the same file again
              if (picked) pickFile(picked);
            }}
          />
          <svg aria-hidden="true" viewBox="0 0 24 24" className="h-9 w-9 text-emerald-600" fill="none">
            <path
              d="M12 16V4m0 0-4 4m4-4 4 4M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
          <span className="text-lg font-semibold text-slate-900">
            {dragging ? "Drop it here" : file ? "Choose a different video" : "Drag the reel here, or click to choose it"}
          </span>
          <span className="text-sm text-slate-500">
            MP4, MOV, M4V or WebM, up to {CHECK_MAX_MB} MB. It&apos;s only used for this check, then deleted.
          </span>
        </label>

        {file && (
          <p className="flex flex-wrap items-baseline justify-between gap-x-3 text-sm">
            <span className="min-w-0 truncate font-medium text-slate-900" title={file.name}>
              {file.name}
            </span>
            <span className="shrink-0 text-slate-500">{formatSize(file.size)}</span>
          </p>
        )}
        {fileError && (
          <p id={fileErrorId} role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800">
            {fileError}
          </p>
        )}

        <div className="flex flex-col gap-1.5">
          <label htmlFor={reelFieldId} className="font-semibold text-slate-900">
            Reel link or ID <span className="font-normal text-slate-500">(optional)</span>
          </label>
          <input
            ref={reelInput}
            id={reelFieldId}
            type="text"
            inputMode="url"
            autoComplete="off"
            spellCheck={false}
            value={reelText}
            disabled={busy}
            placeholder="localhost:3000/v/abc123defg"
            aria-describedby={reelError ? `${reelHelpId} ${reelErrorId}` : reelHelpId}
            aria-invalid={reelError ? true : undefined}
            onChange={(e) => {
              setReelText(e.target.value);
              setReelError(null);
            }}
            className="w-full min-w-0 rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900 placeholder:text-slate-400 focus-visible:border-emerald-500 focus-visible:ring-4 focus-visible:ring-emerald-200 focus-visible:outline-none disabled:opacity-60 aria-invalid:border-red-500"
          />
          <p id={reelHelpId} className="text-sm text-slate-600">
            Paste the verify link that came with the reel. Leave it empty and ClipIt will work out which reel it is.
          </p>
          {reelError && (
            <p id={reelErrorId} role="alert" className="text-sm text-red-800">
              {reelError}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button type="submit" aria-disabled={busy} className={`${primaryButton} aria-disabled:cursor-wait aria-disabled:opacity-60`}>
            Check this video
          </button>
          {phase.kind === "uploading" && (
            <button type="button" className={secondaryButton} onClick={cancel}>
              Cancel
            </button>
          )}
        </div>

        <div aria-live="polite">
          <CheckProgress phase={phase} />
        </div>
      </form>

      <SampleCopies busy={busy} onCheck={checkSample} />

      {phase.kind === "done" && (
        <div className="flex flex-col gap-4">
          <CheckResults result={phase.result} headingRef={headingRef} />
          <button type="button" className={`${secondaryButton} w-fit`} onClick={startOver}>
            Check another video
          </button>
        </div>
      )}
    </div>
  );
}
