"use client";

import { useEffect, useRef, useState } from "react";
import { ApiError, describeError, isAbortError, isNotFound } from "@/lib/api";
import { CHECK_MAX_MB, checkReel, type CheckResult } from "@/lib/verifyApi";

// One value says what the check is doing, so we can never show two states at once.
export type CheckPhase =
  | { kind: "idle" }
  | { kind: "uploading"; percent: number }
  | { kind: "checking" } // the file is sent; the server is comparing frames
  | { kind: "done"; result: CheckResult }
  | { kind: "error"; message: string };

/** The video to check, or a function that goes and gets it (the demo's copies are downloaded first). */
type FileOrFetch = File | ((signal: AbortSignal) => Promise<File>);

function explain(err: unknown, reelId: string | null): string {
  if (reelId && isNotFound(err)) {
    return `We couldn't find reel ${reelId}. Check the link, or leave that box empty and we'll work out which reel it is.`;
  }
  if (err instanceof ApiError && err.status === 413) return `That file is too big. The limit is ${CHECK_MAX_MB} MB.`;
  return describeError(err);
}

/**
 * Send a video to "Check a reel" and follow it until there's a verdict. Used by the Check page and by the
 * demo on the home page, so both always run the same real check.
 * Put headingRef on the verdict's heading: a new verdict gets the keyboard focus and scrolls into view.
 */
export function useReelCheck() {
  const [phase, setPhase] = useState<CheckPhase>({ kind: "idle" });
  const control = useRef<AbortController | null>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const newResult = useRef(false); // true right after a check finishes, until we've shown the verdict

  // If the user leaves this page mid-upload, stop sending the file.
  useEffect(() => () => control.current?.abort(), []);

  // Only once per verdict: when Next shows this page again after you went Back, effects run again,
  // and we shouldn't jump.
  useEffect(() => {
    const heading = headingRef.current;
    if (phase.kind !== "done" || !newResult.current || !heading) return;
    newResult.current = false;
    heading.focus({ preventScroll: true });
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    heading.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  }, [phase.kind]);

  async function check(video: FileOrFetch, reelId: string | null) {
    const upload = new AbortController();
    control.current = upload;
    setPhase({ kind: "uploading", percent: 0 });
    try {
      const file = video instanceof File ? video : await video(upload.signal);
      const result = await checkReel(
        file,
        reelId,
        (percent) => setPhase(percent >= 100 ? { kind: "checking" } : { kind: "uploading", percent }),
        upload.signal,
      );
      newResult.current = true;
      setPhase({ kind: "done", result });
    } catch (err) {
      setPhase(isAbortError(err) ? { kind: "idle" } : { kind: "error", message: explain(err, reelId) });
    } finally {
      control.current = null;
    }
  }

  return {
    phase,
    busy: phase.kind === "uploading" || phase.kind === "checking",
    headingRef,
    check,
    cancel: () => control.current?.abort(),
    reset: () => setPhase({ kind: "idle" }),
  };
}
