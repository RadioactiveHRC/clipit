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

/** Like formatClock, but keeps tenths when there are any: 83.5 -> "1:23.5", 83 -> "1:23". For trimmed clip edges. */
export function formatClockTenths(seconds: number): string {
  const tenths = Math.round(Math.max(0, seconds) * 10);
  const whole = Math.floor(tenths / 10);
  const clock = `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
  return tenths % 10 === 0 ? clock : `${clock}.${tenths % 10}`;
}

/** A clip length: 8 -> "8.0 s". */
export function formatLength(seconds: number): string {
  return `${Math.max(0, seconds).toFixed(1)} s`;
}

/** "2026-12-20T15:41:00Z" -> "Dec 20, 3:41 PM" in the viewer's own time zone. Only call this in the browser. */
export function formatMadeAt(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}
