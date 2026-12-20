// Tiny text formatters shared by several pages.

/** 83.4 -> "1:23" */
export function formatClock(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

/** Time left on a job. Rounds UP, so we say "0:01 left" instead of "0:00 left" while it still runs. */
export function formatEta(seconds: number): string {
  return formatClock(Math.ceil(Math.max(0, seconds)));
}

/** 0.873 -> "87%" */
export function formatPercent(fraction: number): string {
  return `${Math.round(Math.min(Math.max(fraction, 0), 1) * 100)}%`;
}
