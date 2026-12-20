"use client";

import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent } from "react";
import type { Play, PlayStatus, ScoreSecond } from "@/lib/api";
import { formatClock, formatPercent } from "@/lib/format";
import { hotThreshold, playAt, secondIndexAt } from "@/lib/playsMath";
import { SignalBars } from "@/components/SignalBars";

// Colors for the shaded play windows behind the bars.
const WINDOW_FILL: Record<PlayStatus, string> = {
  pending: "rgba(16, 185, 129, 0.10)", // light emerald: found, not decided yet
  approved: "rgba(16, 185, 129, 0.24)", // stronger emerald: kept
  rejected: "rgba(148, 163, 184, 0.16)", // gray: skipped
};
const LABEL_STYLE: Record<PlayStatus, string> = {
  pending: "bg-white text-emerald-800 ring-1 ring-emerald-300",
  approved: "bg-emerald-600 text-white",
  rejected: "bg-slate-100 text-slate-500 line-through",
};
const LEGEND_LABELS: { status: PlayStatus; label: string }[] = [
  { status: "pending", label: "Play (not decided)" },
  { status: "approved", label: "Kept" },
  { status: "rejected", label: "Skipped" },
];
const BAR_COLOR = "#cbd5e1"; // slate-300: an ordinary second
const PLAY_BAR_COLOR = "#059669"; // emerald-600: a second inside a play
const LABEL_ROW_PX = 22;
const LABEL_MIN_GAP_PX = 34; // labels closer than this go on another row so they never overlap

/**
 * One SVG path that draws every second as a bar ("steps"). A 90-minute game has 5,400 seconds;
 * one path is much lighter for the browser than 5,400 separate rectangles.
 * x is in seconds, y is 0 (top) to 100 (bottom), so a total of 1.0 reaches the top.
 */
function stepPath(seconds: ScoreSecond[]): string {
  const parts = ["M0 100"];
  seconds.forEach((second, i) => {
    const y = (100 - Math.min(Math.max(second.total, 0), 1) * 100).toFixed(1);
    parts.push(`L${i} ${y}L${i + 1} ${y}`);
  });
  parts.push(`L${seconds.length} 100Z`);
  return parts.join("");
}

/** Put each play's "#rank" label on the first row where it won't bump into the label before it. */
function labelRows(plays: Play[], minGapSeconds: number): Map<string, number> {
  const rows = new Map<string, number>();
  const lastCenterInRow: number[] = [];
  const byTime = [...plays].sort((a, b) => a.start - b.start);
  for (const play of byTime) {
    const center = (play.start + play.end) / 2;
    let row = lastCenterInRow.findIndex((last) => center - last >= minGapSeconds);
    if (row === -1) row = lastCenterInRow.length;
    lastCenterInRow[row] = center;
    rows.set(play.id, row);
  }
  return rows;
}

/** What a screen reader says about one second. */
function describeSecond(second: ScoreSecond, play: Play | null, hasAudio: boolean): string {
  const crowd = hasAudio ? `, crowd ${formatPercent(second.audio)}` : "";
  const inside = play ? `, inside play ${play.rank}` : "";
  return `${formatClock(second.t)}: total ${formatPercent(second.total)}, speed ${formatPercent(second.speed)}, ball ${formatPercent(second.ball)}${crowd}${inside}`;
}

type GameEnergyChartProps = {
  seconds: ScoreSecond[];
  plays: Play[];
  hasAudio: boolean;
  weights: { speed: number; ball: number; audio: number };
  currentTime: number;
  onSeek: (t: number) => void;
};

/**
 * The whole game as a bar chart: one bar per second, taller = more exciting. Plays are shaded and
 * labeled by rank. Point at (or tap) a bar to see why it scored what it did; click to jump the video.
 */
export function GameEnergyChart({ seconds, plays, hasAudio, weights, currentTime, onSeek }: GameEnergyChartProps) {
  const chartRef = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<number | null>(null); // the second under the mouse or finger
  const [cursor, setCursor] = useState<number | null>(null); // the second picked with the arrow keys
  const [widthPx, setWidthPx] = useState(600);
  const clipId = `plays-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const count = Math.max(seconds.length, 1);

  const path = useMemo(() => stepPath(seconds), [seconds]);
  const threshold = useMemo(() => hotThreshold(seconds.map((s) => s.total)), [seconds]);
  const rows = labelRows(plays, (LABEL_MIN_GAP_PX / widthPx) * count);
  const rowCount = Math.max(1, ...Array.from(rows.values(), (row) => row + 1));

  // Measure the chart so labels know how much room they have (it changes on phones and when resizing).
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;
    const observer = new ResizeObserver(() => setWidthPx(chart.clientWidth || 600));
    observer.observe(chart);
    return () => observer.disconnect();
  }, []);

  if (seconds.length === 0) return null;

  // Which second the readout describes: the one you point at, else the arrow-key one, else the one playing.
  const inspected = hover ?? cursor ?? secondIndexAt(seconds, currentTime);
  const second = seconds[inspected];
  const insidePlay = playAt(plays, second.t + 0.5);
  const percentOf = (t: number) => `${(Math.min(Math.max(t, 0), count) / count) * 100}%`;

  function secondAt(event: MouseEvent<HTMLDivElement>): number {
    const rect = event.currentTarget.getBoundingClientRect();
    const fraction = (event.clientX - rect.left) / rect.width;
    return Math.min(Math.max(Math.floor(fraction * count), 0), count - 1);
  }

  // Arrow keys read one second at a time (Shift: 10), Enter or Space jumps the video there.
  function handleKey(event: KeyboardEvent<HTMLDivElement>) {
    const from = cursor ?? inspected;
    const step = event.shiftKey ? 10 : 1;
    const moves: Record<string, number> = {
      ArrowLeft: from - step,
      ArrowDown: from - step,
      ArrowRight: from + step,
      ArrowUp: from + step,
      PageDown: from - 30,
      PageUp: from + 30,
      Home: 0,
      End: count - 1,
    };
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onSeek(from);
      return;
    }
    if (!(event.key in moves)) return;
    event.preventDefault();
    setCursor(Math.min(Math.max(moves[event.key], 0), count - 1));
  }

  const shares = hasAudio
    ? `${formatPercent(weights.speed)} speed + ${formatPercent(weights.ball)} ball + ${formatPercent(weights.audio)} crowd noise`
    : `${formatPercent(weights.speed / (weights.speed + weights.ball))} speed + ${formatPercent(weights.ball / (weights.speed + weights.ball))} ball (this film has no sound)`;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * count));

  return (
    <section aria-labelledby="energy-heading" className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div>
        <h2 id="energy-heading" className="font-semibold text-slate-900">
          Game energy
        </h2>
        <p className="text-sm text-slate-600">
          Each bar is one second of the game. Taller means more exciting: {shares}, lowered when we can&apos;t see
          you. Seconds above the dashed line are &ldquo;hot&rdquo;, and hot seconds close together become a play.
        </p>
      </div>

      <div className="relative" style={{ paddingTop: rowCount * LABEL_ROW_PX }}>
        {/* "#rank" labels above each play. Decorative: the play cards below list the same plays. */}
        {plays.map((play) => (
          <span
            key={play.id}
            aria-hidden="true"
            className={`pointer-events-none absolute -translate-x-1/2 rounded-full px-1.5 py-0.5 font-mono text-[11px] leading-none font-bold ${LABEL_STYLE[play.status]}`}
            style={{ left: percentOf((play.start + play.end) / 2), top: (rows.get(play.id) ?? 0) * LABEL_ROW_PX + 2 }}
          >
            #{play.rank}
          </span>
        ))}

        <div
          ref={chartRef}
          role="slider"
          tabIndex={0}
          aria-label="Game energy chart. Arrow keys read each second, Enter jumps the video there."
          aria-valuemin={0}
          aria-valuemax={count - 1}
          aria-valuenow={inspected}
          aria-valuetext={describeSecond(second, insidePlay, hasAudio)}
          onKeyDown={handleKey}
          onBlur={() => setCursor(null)}
          onPointerDown={(event) => setHover(secondAt(event))}
          onPointerMove={(event) => setHover(secondAt(event))}
          onPointerLeave={() => setHover(null)}
          onClick={(event) => {
            setCursor(null); // after a click the readout follows the video again
            onSeek(secondAt(event));
          }}
          className="relative h-36 cursor-crosshair touch-manipulation overflow-hidden rounded-md bg-slate-50 focus-visible:ring-4 focus-visible:ring-emerald-300 focus-visible:outline-none sm:h-44"
        >
          <svg
            aria-hidden="true"
            viewBox={`0 0 ${count} 100`}
            preserveAspectRatio="none"
            className="absolute inset-0 h-full w-full"
          >
            <defs>
              <clipPath id={clipId}>
                {plays
                  .filter((play) => play.status !== "rejected")
                  .map((play) => (
                    <rect key={play.id} x={play.start} y={0} width={play.end - play.start} height={100} />
                  ))}
              </clipPath>
            </defs>
            {plays.map((play) => (
              <rect key={play.id} x={play.start} y={0} width={play.end - play.start} height={100} fill={WINDOW_FILL[play.status]} />
            ))}
            <path d={path} fill={BAR_COLOR} />
            {/* The same bars again, but only visible inside plays, so play seconds stand out in green. */}
            <path d={path} fill={PLAY_BAR_COLOR} clipPath={`url(#${clipId})`} />
          </svg>

          {/* The hot line, the second being read, and the playhead are plain boxes: they stay crisp at any width. */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 border-t-2 border-dashed border-amber-500"
            style={{ top: `${(1 - threshold) * 100}%` }}
          />
          {(hover !== null || cursor !== null) && (
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-y-0 bg-slate-900/15"
              style={{ left: percentOf(inspected), width: `max(2px, ${100 / count}%)` }}
            />
          )}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-slate-950"
            style={{ left: percentOf(currentTime) }}
          />
        </div>
      </div>

      <div aria-hidden="true" className="relative h-4 font-mono text-xs text-slate-500">
        {ticks.map((t, i) => (
          <span
            key={i}
            className={`absolute ${i === 0 ? "" : i === ticks.length - 1 ? "-translate-x-full" : "-translate-x-1/2"}`}
            style={{ left: percentOf(t) }}
          >
            {formatClock(t)}
          </span>
        ))}
      </div>

      {/* The readout: why the second you point at (or the one playing) scored what it did. */}
      <div className="grid gap-3 rounded-lg bg-slate-50 p-3 sm:grid-cols-[minmax(10rem,auto)_1fr] sm:items-center">
        <div>
          <p className="text-xs text-slate-500">{hover !== null || cursor !== null ? "Second you picked" : "Second playing now"}</p>
          <p className="font-mono text-2xl font-bold text-slate-900">{formatClock(second.t)}</p>
          <p className="text-sm text-slate-700">
            Score <strong>{formatPercent(second.total)}</strong>
            {second.total >= threshold && <span className="text-amber-700"> · hot</span>}
            {insidePlay && <span> · play #{insidePlay.rank}</span>}
          </p>
          <p className="text-xs text-slate-500">We could see you {formatPercent(second.visible)} of this second.</p>
        </div>
        <SignalBars values={second} hasAudio={hasAudio} compact />
      </div>

      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-600" aria-label="Chart key">
        <li className="flex items-center gap-1.5">
          <span aria-hidden="true" className="h-3 w-3 rounded-sm bg-emerald-600" />
          A second inside a play
        </li>
        <li className="flex items-center gap-1.5">
          <span aria-hidden="true" className="h-3 w-3 rounded-sm bg-slate-300" />
          Any other second
        </li>
        <li className="flex items-center gap-1.5">
          <span aria-hidden="true" className="w-4 border-t-2 border-dashed border-amber-500" />
          Hot line ({formatPercent(threshold)})
        </li>
        {LEGEND_LABELS.map(({ status, label }) => (
          <li key={status} className="flex items-center gap-1.5">
            <span
              aria-hidden="true"
              className={`rounded-full px-1.5 py-0.5 font-mono text-[10px] leading-none font-bold ${LABEL_STYLE[status]}`}
            >
              #1
            </span>
            {label}
          </li>
        ))}
      </ul>
    </section>
  );
}
