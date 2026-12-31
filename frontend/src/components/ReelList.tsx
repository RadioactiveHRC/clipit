"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { describeError, listReels, reelThumbUrl, type Reel, type ReelStatus } from "@/lib/api";
import { formatClockTenths, formatMadeAt } from "@/lib/format";
import { rememberReel } from "@/lib/myReels";

const STATUS_BADGE: Record<ReelStatus, { label: string; style: string }> = {
  rendering: { label: "Being made", style: "bg-amber-100 text-amber-900" },
  done: { label: "Ready", style: "bg-emerald-100 text-emerald-900" },
  error: { label: "Didn't finish", style: "bg-red-100 text-red-900" },
};

export function ReelStatusBadge({ status }: { status: ReelStatus }) {
  const badge = STATUS_BADGE[status];
  return <span className={`shrink-0 rounded-full px-2.5 py-1 text-xs font-bold ${badge.style}`}>{badge.label}</span>;
}

/** Every reel made from this video, newest first, each linking to its own page. Hidden until there is one. */
export function ReelList({ videoId }: { videoId: string }) {
  const [reels, setReels] = useState<Reel[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    listReels(videoId).then(
      (list) => {
        if (cancelled) return;
        list.forEach(rememberReel); // for the reel page: its way back here, and your unblurred reel
        setReels(list);
        setError(null); // the page may be back from being hidden, with an old error on it
      },
      (err) => {
        if (!cancelled) setError(describeError(err));
      },
    );
    return () => {
      cancelled = true;
    };
  }, [videoId]);

  if (error) {
    return (
      <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800">
        We couldn&apos;t load your earlier reels. {error}
      </p>
    );
  }
  if (!reels || reels.length === 0) return null;

  return (
    <section aria-labelledby="reels-heading" className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <h2 id="reels-heading" className="font-semibold text-slate-900">
        Reels you&apos;ve made
      </h2>
      <ul className="flex flex-col gap-2">
        {reels.map((reel) => (
          <li key={reel.reel_id}>
            <Link
              href={`/reels/${encodeURIComponent(reel.reel_id)}`}
              className="flex items-center gap-3 rounded-lg border border-slate-200 p-2 hover:bg-slate-50 focus-visible:ring-4 focus-visible:ring-emerald-300 focus-visible:outline-none"
            >
              {reel.status === "done" ? (
                // eslint-disable-next-line @next/next/no-img-element -- the thumbnail comes from our own API at runtime
                <img src={reelThumbUrl(reel.reel_id)} alt="" className="aspect-video w-24 shrink-0 rounded bg-black object-cover" />
              ) : (
                <span aria-hidden="true" className="aspect-video w-24 shrink-0 rounded bg-slate-200" />
              )}
              <span className="min-w-0 flex-1">
                <span className="block truncate font-semibold text-slate-900">{reel.player.name}</span>
                <span className="block text-sm text-slate-600">
                  {formatMadeAt(reel.created_at)}
                  {reel.clips.length > 0 && ` · ${reel.clips.length} ${reel.clips.length === 1 ? "clip" : "clips"}`}
                  {reel.duration !== null && ` · ${formatClockTenths(reel.duration)}`}
                </span>
              </span>
              <ReelStatusBadge status={reel.status} />
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}
