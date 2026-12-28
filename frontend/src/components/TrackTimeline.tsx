"use client";

import { useRef, type KeyboardEvent, type PointerEvent } from "react";
import type { Track } from "@/lib/api";
import { formatClock, formatClockTenths, formatLength, formatPercent } from "@/lib/format";
import { buildSegments, gapsToFill, lostSeconds, type SegmentKind } from "@/lib/trackMath";

const SEGMENT_COLORS: Record<SegmentKind, string> = {
  found: "bg-emerald-500",
  reacquired: "bg-orange-400",
  lost: "bg-rose-300",
};

const LEGEND: { kind: SegmentKind; label: string }[] = [
  { kind: "found", label: "Following you" },
  { kind: "reacquired", label: "Found you again" },
  { kind: "lost", label: "Lost you" },
];

// The most gaps we list as "jump to" buttons, so a messy track doesn't flood the page.
const MAX_GAP_BUTTONS = 6;

/** Length of the timeline: the video's length, or the last tracked moment if that's later. */
export function timelineLength(track: Track, duration: number): number {
  const last = track.points[track.points.length - 1];
  return Math.max(duration, last ? last.t + 1 / track.sample_fps : 0, 0.1);
}

type TrackTimelineProps = {
  track: Track;
  duration: number;
  currentTime: number;
  onSeek: (t: number) => void;
};

/** A colored strip of the whole game: green = found, orange = found again, red = lost. Click to jump. */
export function TrackTimeline({ track, duration, currentTime, onSeek }: TrackTimelineProps) {
  const stripRef = useRef<HTMLDivElement>(null);
  const total = timelineLength(track, duration);
  const segments = buildSegments(track.points, 1 / track.sample_fps, total);
  const percentOf = (t: number) => `${(Math.min(Math.max(t, 0), total) / total) * 100}%`;

  function seekToPointer(event: PointerEvent<HTMLDivElement>) {
    const strip = stripRef.current;
    if (!strip) return;
    const rect = strip.getBoundingClientRect();
    const fraction = Math.min(Math.max((event.clientX - rect.left) / rect.width, 0), 1);
    onSeek(fraction * total);
  }

  // Keyboard users move with the arrow keys, like on any slider.
  function handleKey(event: KeyboardEvent<HTMLDivElement>) {
    const step = event.shiftKey ? 30 : 5;
    const moves: Record<string, number> = {
      ArrowLeft: currentTime - step,
      ArrowDown: currentTime - step,
      ArrowRight: currentTime + step,
      ArrowUp: currentTime + step,
      PageDown: currentTime - 30,
      PageUp: currentTime + 30,
      Home: 0,
      End: total,
    };
    if (!(event.key in moves)) return;
    event.preventDefault();
    onSeek(Math.min(Math.max(moves[event.key], 0), total));
  }

  return (
    <div className="flex flex-col gap-1.5">
      {/* Anchor markers: the moments you confirmed. Click one to jump there. */}
      <div className="relative h-4">
        {track.anchors.map((anchor, index) => (
          <button
            key={anchor.t}
            type="button"
            onClick={() => onSeek(anchor.t)}
            aria-label={`Jump to ${index === 0 ? "your pick" : "your fix"} at ${formatClock(anchor.t)}`}
            title={`${index === 0 ? "Your pick" : "Your fix"} at ${formatClock(anchor.t)}`}
            className="absolute top-0 flex h-4 w-4 -translate-x-1/2 items-center justify-center rounded focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
            style={{ left: percentOf(anchor.t) }}
          >
            <span aria-hidden="true" className="h-2.5 w-2.5 rotate-45 rounded-[2px] bg-slate-900" />
          </button>
        ))}
      </div>

      <div
        ref={stripRef}
        role="slider"
        tabIndex={0}
        aria-label="Tracking timeline. Choose a moment to jump the video there."
        aria-valuemin={0}
        aria-valuemax={Math.round(total)}
        aria-valuenow={Math.round(currentTime)}
        aria-valuetext={`${formatClock(currentTime)} of ${formatClock(total)}`}
        onKeyDown={handleKey}
        onPointerDown={(event) => {
          // Capture the pointer so dragging keeps scrubbing even if the finger slides off the strip.
          event.currentTarget.setPointerCapture(event.pointerId);
          seekToPointer(event);
        }}
        onPointerMove={(event) => {
          if (event.currentTarget.hasPointerCapture(event.pointerId)) seekToPointer(event);
        }}
        className="relative h-8 cursor-pointer touch-pan-y overflow-hidden rounded-md bg-slate-200 focus-visible:ring-4 focus-visible:ring-emerald-300 focus-visible:outline-none"
      >
        {segments.map((segment) => (
          <div
            key={`${segment.kind}-${segment.start}`}
            className={`absolute inset-y-0 ${SEGMENT_COLORS[segment.kind]}`}
            style={{ left: percentOf(segment.start), width: `${((segment.end - segment.start) / total) * 100}%` }}
          />
        ))}
        {/* The playhead: where the video is right now. */}
        <div
          aria-hidden="true"
          className="absolute inset-y-0 w-0.5 -translate-x-1/2 bg-slate-950 shadow-[0_0_0_1px_rgba(255,255,255,0.8)]"
          style={{ left: percentOf(currentTime) }}
        />
      </div>

      <div className="flex justify-between font-mono text-xs text-slate-500">
        <span>0:00</span>
        <span>{formatClock(total)}</span>
      </div>

      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-600" aria-label="Timeline colors">
        {LEGEND.map((item) => (
          <li key={item.kind} className="flex items-center gap-1.5">
            <span aria-hidden="true" className={`h-3 w-3 rounded-sm ${SEGMENT_COLORS[item.kind]}`} />
            {item.label}
          </li>
        ))}
        <li className="flex items-center gap-1.5">
          <span aria-hidden="true" className="h-2.5 w-2.5 rotate-45 rounded-[2px] bg-slate-900" />
          Moment you confirmed
        </li>
      </ul>
    </div>
  );
}

/** Three numbers that say how well tracking went, plus buttons to jump to the gaps. */
export function TrackSummary({ track, onSeek }: { track: Track; onSeek: (t: number) => void }) {
  const { coverage, reacquisitions, lost_segments: allGaps } = track.summary;
  const sample = 1 / track.sample_fps;
  const lost = lostSeconds(allGaps, sample);
  const gaps = gapsToFill(allGaps, sample);
  // A few seconds of a long game would round to "0%", as if we had never found you.
  const found = coverage > 0 && coverage < 0.01 ? "<1%" : formatPercent(coverage);
  const inGaps = gaps.length > 0 ? `in ${gaps.length} ${gaps.length === 1 ? "gap" : "gaps"}` : "in short blinks";

  return (
    <section aria-label="Tracking summary" className="flex flex-col gap-3">
      <dl className="grid grid-cols-3 gap-3">
        <Stat label="Found you" value={found} hint="of the game" />
        <Stat label="Found you again" value={String(reacquisitions)} hint={reacquisitions === 1 ? "time" : "times"} />
        <Stat label="Lost you" value={lost < 60 ? formatLength(lost) : formatClock(lost)} hint={lost > 0 ? inGaps : "never"} />
      </dl>
      {gaps.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <span className="text-slate-600">{gaps.length > 1 ? "Longest gaps:" : "Check the gap:"}</span>
          {gaps.slice(0, MAX_GAP_BUTTONS).map(([start, end]) => (
            <button
              key={start}
              type="button"
              onClick={() => onSeek(start)}
              className="rounded-md border border-rose-200 bg-rose-50 px-2 py-1 font-mono text-xs text-rose-900 hover:bg-rose-100 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
            >
              {/* A gap ends when the last lost moment is over. */}
              {formatClockTenths(start)}–{formatClockTenths(end + sample)}
            </button>
          ))}
          {gaps.length > MAX_GAP_BUTTONS && (
            <span className="text-slate-500">and {gaps.length - MAX_GAP_BUTTONS} more</span>
          )}
        </div>
      )}
    </section>
  );
}

function Stat({ label, value, hint }: { label: string; value: string; hint: string }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm sm:p-4">
      <dt className="text-xs font-medium text-slate-500 sm:text-sm">{label}</dt>
      <dd className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">{value}</dd>
      <dd className="text-xs text-slate-500">{hint}</dd>
    </div>
  );
}
