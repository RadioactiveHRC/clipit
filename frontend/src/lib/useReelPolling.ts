import { useEffect, useEffectEvent, useState } from "react";
import { describeError, getReel, type PublicReel } from "@/lib/api";

// Same pace as job polling: once a second feels live without spamming a busy laptop.
const POLL_MS = 1000;

/**
 * While the reel is still rendering, ask the server about it about once a second and pass each
 * answer to onUpdate. It stops by itself when the reel is done or failed, and when the page
 * closes (the cleanup clears the timer).
 *
 * Returns a message while the server isn't answering. We keep trying anyway.
 */
export function useReelPolling(reel: PublicReel | null, onUpdate: (next: PublicReel) => void): string | null {
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [failedChecks, setFailedChecks] = useState(0); // bumping this schedules another check
  const report = useEffectEvent(onUpdate);
  const rendering = reel?.status === "rendering";

  useEffect(() => {
    if (!reel || reel.status !== "rendering") return;
    let cancelled = false;
    // One check at a time: each new answer changes `reel`, which runs this effect again.
    const timer = window.setTimeout(async () => {
      try {
        const next = await getReel(reel.reel_id);
        if (cancelled) return;
        setConnectionError(null);
        report(next);
      } catch (err) {
        if (cancelled) return;
        setConnectionError(describeError(err));
        setFailedChecks((n) => n + 1);
      }
    }, POLL_MS);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [reel, failedChecks]);

  return rendering ? connectionError : null;
}
