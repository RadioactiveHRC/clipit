"use client";

import Link from "next/link";
import { useRef } from "react";
import { fetchSample, sampleUrl, useDemo, type Demo } from "@/lib/demo";
import { usePauseWhenHidden } from "@/lib/usePauseWhenHidden";
import { useReelCheck } from "@/lib/useReelCheck";
import { CheckProgress } from "@/components/CheckProgress";
import { CheckResults } from "@/components/CheckResults";
import { primaryButton, secondaryButton } from "@/components/buttonStyles";

const CARD = "rounded-2xl border border-slate-200 bg-white p-4 shadow-sm sm:p-6";

/** "One goal in this reel isn't in the game film. Which one?" Then the real checker answers. */
export function DemoChallenge() {
  const state = useDemo();
  if (state.kind === "loading") {
    return (
      <div role="status" className={CARD}>
        <div className="aspect-video w-full animate-pulse rounded-xl bg-slate-200 lg:w-3/5" />
        <p className="mt-3 text-sm text-slate-600">Loading the demo…</p>
      </div>
    );
  }
  if (state.kind === "ready") return <Challenge demo={state.demo} />;
  return (
    <div className={CARD}>
      <h2 className="text-xl font-bold tracking-tight">
        {state.kind === "error" ? "We couldn't load the demo" : "The demo game isn't here yet"}
      </h2>
      <p className="mt-1 text-slate-600">
        {state.kind === "error" ? (
          state.message
        ) : (
          <>
            Run <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-sm">make demo</code> once (one to
            three minutes), then reload this page. You can also upload your own game film.
          </>
        )}
      </p>
    </div>
  );
}

function Challenge({ demo }: { demo: Demo }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  usePauseWhenHidden(videoRef);
  const { phase, busy, headingRef, check } = useReelCheck();

  function askClipIt() {
    if (busy) return;
    videoRef.current?.pause();
    void check((signal) => fetchSample("added-play", signal), demo.reel_id);
  }

  return (
    <div className="flex flex-col gap-6">
      <div className={`${CARD} grid items-center gap-6 lg:grid-cols-5`}>
        <video
          ref={videoRef}
          src={sampleUrl("added-play")}
          controls
          playsInline // phones play it inside the page instead of jumping to full screen
          preload="metadata"
          className="aspect-video w-full rounded-xl bg-black lg:col-span-3"
          aria-label="A highlight reel with one goal that isn't in the game film"
        >
          Your browser can&apos;t play this video.
        </video>
        <div className="flex flex-col items-start gap-4 lg:col-span-2">
          <h2 className="text-2xl font-bold tracking-tight">One goal in this reel never happened. Can you spot it?</h2>
          <p className="text-slate-600">
            The game is drawn by code, and one play was added afterwards. It has the same shirts, the same scoreboard
            and even the same &ldquo;Verified by ClipIt&rdquo; badge.
          </p>
          <button type="button" aria-disabled={busy} onClick={askClipIt} className={`${primaryButton} aria-disabled:cursor-wait aria-disabled:opacity-60`}>
            Ask ClipIt
          </button>
          <div aria-live="polite" className="w-full">
            <CheckProgress phase={phase} />
          </div>
        </div>
      </div>
      {phase.kind === "done" && (
        <div className={`${CARD} flex flex-col gap-4`}>
          <CheckResults result={phase.result} headingRef={headingRef} />
          <Link href="/check" className={`${secondaryButton} w-fit`}>
            Check other copies
          </Link>
        </div>
      )}
    </div>
  );
}
