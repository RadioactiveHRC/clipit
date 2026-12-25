import type { FrameTracks } from "@/lib/api";
import { formatClock } from "@/lib/format";
import { primaryButton, secondaryButton } from "@/components/buttonStyles";

// Fixing the track goes through these steps. One value, so we never show two at once.
export type FixState =
  | { kind: "off" }
  | { kind: "loading"; t: number } // asking the server who was on screen
  | { kind: "picking"; frame: FrameTracks } // boxes are shown, waiting for a tap
  | { kind: "saving"; frame: FrameTracks; personId: number }; // re-following with the new anchor

type FixPanelProps = {
  fix: FixState;
  gapsLeft: number;
  filling: boolean; // walking through the gaps one by one, instead of fixing a single moment
  onStart: () => void;
  onFillGaps: () => void;
  onSkip: () => void;
  onCancel: () => void;
};

/** The buttons that start a fix, and the instructions while you pick yourself. */
export function FixPanel(props: FixPanelProps) {
  const { fix, gapsLeft, filling, onSkip, onCancel } = props;
  if (fix.kind === "off") return <StartPanel {...props} />;

  const saving = fix.kind === "saving";
  // It sticks to the bottom of the screen, so the buttons and the video are in view together.
  return (
    <div
      aria-live="polite"
      className="sticky bottom-3 z-20 flex flex-col gap-3 rounded-xl border border-amber-300 bg-amber-50 p-4 shadow-lg sm:flex-row sm:items-center sm:justify-between"
    >
      <p className="text-sm font-medium text-amber-950">
        {instructions(fix, filling)}
        {filling && <span className="block font-normal text-amber-900">{countGaps(gapsLeft)} left in the game.</span>}
      </p>
      <div className="flex shrink-0 gap-2">
        {filling && (
          <button
            type="button"
            className={`${secondaryButton} flex-1 whitespace-nowrap`}
            onClick={onSkip}
            disabled={fix.kind !== "picking"}
          >
            I&apos;m not here
          </button>
        )}
        <button type="button" className={`${secondaryButton} flex-1`} onClick={onCancel} disabled={saving}>
          {filling ? "Stop" : "Cancel"}
        </button>
      </div>
    </div>
  );
}

function StartPanel({ gapsLeft, onStart, onFillGaps }: FixPanelProps) {
  return (
    <div className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      {gapsLeft > 0 && (
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-sm text-slate-700">
            <strong className="font-semibold text-slate-900">We lost you in {countGaps(gapsLeft)}.</strong> When someone
            in your colors is around, we don&apos;t guess who is you. Tap yourself instead: it starts where the video is
            now, so jump to your best moments first.
          </p>
          <button type="button" className={`${primaryButton} shrink-0`} onClick={onFillGaps}>
            Fill the gaps
          </button>
        </div>
      )}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <p className="text-sm text-slate-700">
          Box on the wrong player? Stop the video where you&apos;re clearly visible, then fix it.
        </p>
        <button
          type="button"
          className={`${gapsLeft > 0 ? secondaryButton : primaryButton} shrink-0`}
          onClick={onStart}
        >
          Fix the track here
        </button>
      </div>
    </div>
  );
}

function countGaps(count: number): string {
  return `${count} ${count === 1 ? "gap" : "gaps"}`;
}

function instructions(fix: Exclude<FixState, { kind: "off" }>, filling: boolean): string {
  if (fix.kind === "loading") return `Finding everyone at ${formatClock(fix.t)}…`;
  if (fix.kind === "saving") return "Saving and re-following you…";
  const count = fix.frame.people.length;
  const when = formatClock(fix.frame.t);
  if (count === 0) {
    return `Nobody was detected at ${when}. ${filling ? "Go on to the next moment." : "Cancel and try a moment nearby."}`;
  }
  return `We found ${count} ${count === 1 ? "person" : "people"} at ${when}. Tap the box around you.`;
}
