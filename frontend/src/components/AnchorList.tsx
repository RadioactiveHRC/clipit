import Link from "next/link";
import type { Anchor } from "@/lib/api";
import { secondaryButton } from "@/components/buttonStyles";
import { formatClock } from "@/lib/format";

type AnchorListProps = {
  videoId: string;
  anchors: Anchor[];
  removingT: number | null; // the anchor being removed right now, if any
  onJump: (t: number) => void;
  onRemove: (t: number) => void;
};

/**
 * Every moment you told ClipIt "that's me". The first one is your pick from the select page
 * (change it there); the others are fixes and can be removed.
 */
export function AnchorList({ videoId, anchors, removingT, onJump, onRemove }: AnchorListProps) {
  // Show them in time order, but remember which one came first (your original pick).
  const rows = anchors.map((anchor, index) => ({ anchor, isPick: index === 0 })).sort((a, b) => a.anchor.t - b.anchor.t);

  return (
    <section aria-labelledby="anchors-heading" className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <h2 id="anchors-heading" className="font-semibold text-slate-900">
        Moments you confirmed
      </h2>
      <p className="text-sm text-slate-600">
        ClipIt follows you forward from each of these until the next one. A fix also repairs up to 5 seconds
        before it, if the box had jumped to someone else there. More fixes mean a more reliable track.
      </p>
      <ul className="mt-3 flex flex-col divide-y divide-slate-100">
        {rows.map(({ anchor, isPick }) => (
          <li key={anchor.t} className="flex flex-wrap items-center justify-between gap-2 py-2">
            <button
              type="button"
              onClick={() => onJump(anchor.t)}
              className="rounded text-left text-sm text-slate-800 hover:text-emerald-700 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
            >
              <span className="font-mono font-semibold">{formatClock(anchor.t)}</span>{" "}
              {isPick ? "Your pick" : "Your fix"}
              <span className="sr-only"> (jump the video here)</span>
            </button>
            {isPick ? (
              <Link href={`/videos/${encodeURIComponent(videoId)}/select`} className={`${secondaryButton} px-3 py-1.5`}>
                Change pick
              </Link>
            ) : (
              <button
                type="button"
                className={`${secondaryButton} px-3 py-1.5`}
                disabled={removingT !== null}
                onClick={() => onRemove(anchor.t)}
                aria-label={`Remove your fix at ${formatClock(anchor.t)}`}
              >
                {removingT === anchor.t ? "Removing…" : "Remove"}
              </button>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}
