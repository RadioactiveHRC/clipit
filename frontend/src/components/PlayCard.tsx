"use client";

import type { Play, PlayStatus } from "@/lib/api";
import { formatClock, formatClockTenths, formatLength } from "@/lib/format";
import { isTrimmed, playLength, TRIM_STEP_SECONDS, type TrimEdge } from "@/lib/playsMath";
import { SignalBars } from "@/components/SignalBars";
import { secondaryButton } from "@/components/buttonStyles";

const CARD_STYLE: Record<PlayStatus, string> = {
  pending: "border-slate-200 bg-white",
  approved: "border-emerald-500 bg-emerald-50/60 ring-1 ring-emerald-500",
  rejected: "border-slate-200 bg-slate-50 opacity-75",
};

// Small square buttons for the trim controls.
const nudgeButton =
  "rounded-md border border-slate-300 bg-white px-2 py-1 font-mono text-xs font-semibold text-slate-800 hover:bg-slate-50 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none aria-disabled:cursor-wait aria-disabled:opacity-50";

type PlayCardProps = {
  play: Play;
  hasAudio: boolean;
  saving: boolean; // a change for this play is on its way to the server
  error: string | null;
  previewing: boolean;
  onPreview: () => void; // starts the preview, or stops it if this play is already playing
  onStatus: (status: PlayStatus) => void;
  onTrim: (edge: TrimEdge, delta: number) => void;
  onReset: () => void;
};

/** One play: when it happened, why ClipIt picked it, and Keep / Skip / trim. */
export function PlayCard({ play, hasAudio, saving, error, previewing, onPreview, onStatus, onTrim, onReset }: PlayCardProps) {
  const titleId = `play-${play.id}-title`;
  const kept = play.status === "approved";
  const skipped = play.status === "rejected";
  const trimmed = isTrimmed(play);

  // While saving we use aria-disabled instead of disabled: a disabled button drops keyboard focus,
  // which would throw keyboard users back to the top of the page after every click.
  const guard = (action: () => void) => () => {
    if (!saving) action();
  };

  return (
    <article aria-labelledby={titleId} className={`flex flex-col gap-3 rounded-xl border p-4 shadow-sm ${CARD_STYLE[play.status]}`}>
      <header className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-3">
          <span
            className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-full font-mono text-sm font-bold ${
              kept ? "bg-emerald-600 text-white" : "bg-slate-900 text-white"
            }`}
          >
            <span className="sr-only">Play rank </span>#{play.rank}
          </span>
          <div>
            <h3 id={titleId} className="font-mono text-lg font-bold text-slate-900">
              {formatClockTenths(play.start)}–{formatClockTenths(play.end)}
            </h3>
            <p className="text-sm text-slate-600">
              {formatLength(playLength(play))}
              {trimmed && " · trimmed"}
            </p>
          </div>
        </div>
        {kept && (
          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-600 px-2.5 py-1 text-xs font-bold text-white">
            <CheckIcon /> Kept
          </span>
        )}
        {skipped && <span className="rounded-full bg-slate-200 px-2.5 py-1 text-xs font-bold text-slate-600">Skipped</span>}
      </header>

      <ul aria-label="Why ClipIt picked this play" className="flex flex-wrap gap-1.5">
        {play.reasons.length > 0 ? (
          play.reasons.map((reason) => (
            <li key={reason} className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-900">
              {reason}
            </li>
          ))
        ) : (
          <li className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-xs text-slate-600">A mix of signals</li>
        )}
      </ul>

      <div>
        <p className="mb-1 text-xs text-slate-500">At its peak ({formatClock(play.peak_t)})</p>
        <SignalBars values={play.breakdown} hasAudio={hasAudio} compact />
      </div>

      <div className="flex flex-wrap gap-2">
        <button type="button" className={`${secondaryButton} px-3 py-1.5`} onClick={onPreview} aria-describedby={titleId}>
          {previewing ? "Stop preview" : "Preview"}
        </button>
        <button
          type="button"
          aria-pressed={kept}
          aria-disabled={saving}
          aria-describedby={titleId}
          onClick={guard(() => onStatus(kept ? "pending" : "approved"))}
          className={`inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-sm font-semibold transition focus-visible:ring-4 focus-visible:ring-emerald-300 focus-visible:outline-none aria-disabled:cursor-wait ${
            kept ? "bg-emerald-600 text-white hover:bg-emerald-700" : "border border-emerald-600 bg-white text-emerald-800 hover:bg-emerald-50"
          }`}
        >
          {kept && <CheckIcon />} Keep
        </button>
        <button
          type="button"
          aria-pressed={skipped}
          aria-disabled={saving}
          aria-describedby={titleId}
          onClick={guard(() => onStatus(skipped ? "pending" : "rejected"))}
          className={`rounded-lg px-3 py-1.5 text-sm font-semibold transition focus-visible:ring-4 focus-visible:ring-emerald-300 focus-visible:outline-none aria-disabled:cursor-wait ${
            skipped ? "bg-slate-700 text-white hover:bg-slate-800" : "border border-slate-300 bg-white text-slate-800 hover:bg-slate-50"
          }`}
        >
          Skip
        </button>
        {saving && (
          <span role="status" className="self-center text-xs text-slate-500">
            Saving…
          </span>
        )}
      </div>

      <fieldset className="flex flex-col gap-2 border-t border-slate-200 pt-3">
        <legend className="sr-only">Trim this clip</legend>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
          <TrimControl label="Start" edge="start" value={play.start} saving={saving} onTrim={onTrim} />
          <TrimControl label="End" edge="end" value={play.end} saving={saving} onTrim={onTrim} />
          {trimmed && (
            <button
              type="button"
              aria-disabled={saving}
              onClick={guard(onReset)}
              className="rounded text-sm font-semibold text-emerald-700 underline underline-offset-2 hover:text-emerald-800 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none aria-disabled:cursor-wait"
            >
              Reset to {formatClockTenths(play.original.start)}–{formatClockTenths(play.original.end)}
            </button>
          )}
        </div>
      </fieldset>

      {error && (
        <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800">
          {error}
        </p>
      )}
    </article>
  );
}

type TrimControlProps = {
  label: "Start" | "End";
  edge: TrimEdge;
  value: number;
  saving: boolean;
  onTrim: (edge: TrimEdge, delta: number) => void;
};

/** "Start 2:13.5 [−0.5] [+0.5]": nudge one edge of the clip half a second at a time. */
function TrimControl({ label, edge, value, saving, onTrim }: TrimControlProps) {
  const word = label.toLowerCase();
  return (
    <div className="flex items-center gap-1.5">
      <span className="w-9 text-slate-600">{label}</span>
      <span className="w-14 font-mono font-semibold text-slate-900">{formatClockTenths(value)}</span>
      <button
        type="button"
        className={nudgeButton}
        aria-disabled={saving}
        aria-label={`${label} ${TRIM_STEP_SECONDS} seconds earlier`}
        title={`Move the ${word} ${TRIM_STEP_SECONDS} s earlier`}
        onClick={() => !saving && onTrim(edge, -TRIM_STEP_SECONDS)}
      >
        −{TRIM_STEP_SECONDS}
      </button>
      <button
        type="button"
        className={nudgeButton}
        aria-disabled={saving}
        aria-label={`${label} ${TRIM_STEP_SECONDS} seconds later`}
        title={`Move the ${word} ${TRIM_STEP_SECONDS} s later`}
        onClick={() => !saving && onTrim(edge, TRIM_STEP_SECONDS)}
      >
        +{TRIM_STEP_SECONDS}
      </button>
    </div>
  );
}

/** A check mark drawn with a line, so it looks the same in every font. */
function CheckIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 16 16" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth={2.5}>
      <path d="M3 8.5l3 3 7-7" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}
