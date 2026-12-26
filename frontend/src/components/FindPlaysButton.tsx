"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { describeError, isConflict, startPlays } from "@/lib/api";
import { useStarting } from "@/lib/useStarting";
import { primaryButton } from "@/components/buttonStyles";

/**
 * The last step on the track page: ask the server to find your plays, then open the plays page,
 * which shows the progress. Shown once the track looks right.
 */
export function FindPlaysButton({ videoId }: { videoId: string }) {
  const router = useRouter();
  const [starting, setStarting] = useStarting();
  const [error, setError] = useState<string | null>(null);
  const playsHref = `/videos/${encodeURIComponent(videoId)}/plays`;

  async function findPlays() {
    setStarting(true);
    setError(null);
    try {
      await startPlays(videoId);
      router.push(playsHref);
    } catch (err) {
      // 409 means plays are already being found: the plays page will show that job's progress.
      if (isConflict(err)) {
        router.push(playsHref);
        return;
      }
      setError(describeError(err)); // e.g. "Track your player first" from the server
      setStarting(false); // on success we keep "Starting…" until the next page appears
    }
  }

  return (
    <section
      aria-labelledby="find-plays-heading"
      className="flex flex-col items-start gap-3 rounded-2xl border border-emerald-200 bg-emerald-50 p-5"
    >
      <div>
        <h2 id="find-plays-heading" className="text-lg font-bold tracking-tight text-emerald-950">
          Track looks right? Find your plays.
        </h2>
        <p className="text-sm text-emerald-900/80">
          ClipIt scores every second where it found you by how fast you move, whether the ball is near you, and how
          loud the crowd gets, then picks your best moments. Gaps can&apos;t have plays, so fill the ones around your
          best moments first.
        </p>
      </div>
      <button
        type="button"
        className={`${primaryButton} px-6 py-3 text-base`}
        disabled={starting}
        onClick={findPlays}
      >
        {starting ? "Starting…" : "Next: find my plays"}
      </button>
      {error && (
        <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800">
          {error}
        </p>
      )}
    </section>
  );
}
