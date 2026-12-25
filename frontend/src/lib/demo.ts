"use client";

import { useEffect, useState } from "react";
import { API_URL, ApiError, BACKEND_DOWN, describeError, isAbortError, request } from "@/lib/api";

/** GET /api/demo: the ready-made game, once `make demo` has been run. */
export type Demo = { ready: true; video_id: string; reel_id: string; samples: SampleName[] };
type NoDemo = { ready: false };

export type SampleName = "smaller" | "added-play" | "other-name";

/** The copies of the demo reel people can check (made by backend/clipit/demo/samples.py). */
export const SAMPLES: Record<SampleName, { title: string; detail: string }> = {
  smaller: { title: "Sent through a chat app", detail: "Smaller and blurrier. Nothing else was changed." },
  "added-play": { title: "With an extra goal", detail: "Somebody put in a goal that isn't in the game film." },
  "other-name": { title: "With another name", detail: "The same plays, but the title card names somebody else." },
};

export type DemoState =
  | { kind: "loading" }
  | { kind: "ready"; demo: Demo }
  | { kind: "none" } // the server is fine, but nobody ran `make demo` yet
  | { kind: "error"; message: string };

// Several parts of the home page ask for the demo at the same moment. They share one request.
let asking: Promise<Demo | NoDemo> | null = null;

function getDemo(): Promise<Demo | NoDemo> {
  asking ??= request<Demo | NoDemo>("/api/demo").finally(() => {
    asking = null; // the next visit asks again, so a demo built a moment ago shows up
  });
  return asking;
}

export function useDemo(): DemoState {
  const [state, setState] = useState<DemoState>({ kind: "loading" });
  useEffect(() => {
    let cancelled = false;
    getDemo().then(
      (demo) => {
        if (!cancelled) setState(demo.ready ? { kind: "ready", demo } : { kind: "none" });
      },
      (err) => {
        if (!cancelled) setState({ kind: "error", message: describeError(err) });
      },
    );
    return () => {
      cancelled = true;
    };
  }, []);
  return state;
}

export function sampleUrl(name: SampleName): string {
  return `${API_URL}/api/demo/samples/${name}.mp4`;
}

/** Download one of the copies, so it can be uploaded to the checker like any other file. */
export async function fetchSample(name: SampleName, signal: AbortSignal): Promise<File> {
  let res: Response;
  try {
    res = await fetch(sampleUrl(name), { signal });
  } catch (err) {
    if (isAbortError(err)) throw err;
    throw new ApiError(BACKEND_DOWN, 0);
  }
  if (!res.ok) throw new ApiError("We couldn't load that demo video. Please try again.", res.status);
  return new File([await res.blob()], `${name}.mp4`, { type: "video/mp4" });
}
