import { formatPercent } from "@/lib/format";

// One color per signal, used everywhere on the plays page so "Speed" always looks the same.
export const SIGNAL_COLORS = {
  speed: "bg-emerald-600",
  ball: "bg-amber-500",
  audio: "bg-sky-500",
} as const;

export type SignalValues = { speed: number; ball: number; audio: number };

type SignalBarsProps = {
  values: SignalValues;
  hasAudio: boolean; // false when the film has no sound, so "Crowd" can't be measured
  compact?: boolean;
};

/** Three small bars: how strong speed, ball and crowd noise were (0 to 100%). */
export function SignalBars({ values, hasAudio, compact = false }: SignalBarsProps) {
  const rows: { key: keyof SignalValues; label: string; value: number | null }[] = [
    { key: "speed", label: "Speed", value: values.speed },
    { key: "ball", label: "Ball", value: values.ball },
    { key: "audio", label: "Crowd", value: hasAudio ? values.audio : null },
  ];

  return (
    <dl className={`grid gap-1 ${compact ? "text-xs" : "text-sm"}`}>
      {rows.map((row) => (
        <div key={row.key} className="grid grid-cols-[3.5rem_1fr_4.5rem] items-center gap-2">
          <dt className="text-slate-600">{row.label}</dt>
          {/* The bar is a picture of the number next to it, so screen readers just read the number. */}
          <div aria-hidden="true" className="h-2 overflow-hidden rounded-full bg-slate-100">
            {row.value !== null && (
              <div
                className={`h-full rounded-full ${SIGNAL_COLORS[row.key]}`}
                style={{ width: formatPercent(row.value) }}
              />
            )}
          </div>
          <dd className="text-right font-mono text-slate-800">
            {row.value === null ? <span className="text-slate-400">no sound</span> : formatPercent(row.value)}
          </dd>
        </div>
      ))}
    </dl>
  );
}
