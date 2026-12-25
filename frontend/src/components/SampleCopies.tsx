"use client";

import { useId } from "react";
import { SAMPLES, useDemo, type Demo, type SampleName } from "@/lib/demo";

/** "No reel at hand?": copies of the demo reel to check with one tap. Shows nothing if there is no demo. */
export function SampleCopies({ busy, onCheck }: { busy: boolean; onCheck: (demo: Demo, name: SampleName) => void }) {
  const state = useDemo();
  const headingId = useId();
  if (state.kind !== "ready") return null;

  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-3">
      <div>
        <h2 id={headingId} className="text-lg font-bold tracking-tight text-slate-900">
          No reel at hand? Check one of these
        </h2>
        <p className="text-sm text-slate-600">
          Three copies of our demo reel, from a game drawn by code. Each one goes through the same check as an upload.
        </p>
      </div>
      <ul className="grid gap-3 sm:grid-cols-3">
        {state.demo.samples.map((name) => (
          <li key={name} className="flex">
            <button
              type="button"
              aria-disabled={busy}
              onClick={() => onCheck(state.demo, name)}
              className="flex w-full flex-col gap-1 rounded-xl border border-slate-200 bg-white p-4 text-left shadow-sm transition hover:border-emerald-500 focus-visible:ring-4 focus-visible:ring-emerald-300 focus-visible:outline-none aria-disabled:cursor-wait aria-disabled:opacity-60"
            >
              <span className="font-semibold text-slate-900">{SAMPLES[name].title}</span>
              <span className="text-sm text-slate-600">{SAMPLES[name].detail}</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
