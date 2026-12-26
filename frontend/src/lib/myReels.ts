// What this browser remembers about YOUR reels: which game film each one came from, and where the
// unblurred one is when the public one is blurred.
//
// The reel page needs both, but they must not be in the page's address: people share a reel by copying
// the address bar. Whoever has the film's id can open the whole game, and the unblurred reel shows everybody.

import { useSyncExternalStore } from "react";
import type { Reel } from "@/lib/api";

const FILM_ID = /^[0-9a-f]{12}$/; // game film ids are 12 lowercase hex characters
const ORIGINAL = /^\/api\/reels\/[a-z0-9]{10}\/original\/[A-Za-z0-9_-]+\.mp4$/;

const filmKey = (reelId: string) => `clipit:film-of:${reelId}`;
const originalKey = (reelId: string) => `clipit:original-of:${reelId}`;

// The same again, until this tab is closed or reloaded: some browsers don't let us save anything.
const inThisTab = new Map<string, string>();

/** Called wherever the owner makes a reel or sees it in their list. */
export function rememberReel(reel: Reel): void {
  save(filmKey(reel.reel_id), reel.video_id);
  if (reel.original_url) save(originalKey(reel.reel_id), reel.original_url);
}

function save(key: string, value: string): void {
  inThisTab.set(key, value);
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Blocked or full: this tab still knows.
  }
}

function read(key: string, shape: RegExp): string | null {
  let saved = inThisTab.get(key) ?? null;
  try {
    saved = window.localStorage.getItem(key) ?? saved;
  } catch {
    // Blocked: what this tab knows has to do.
  }
  return saved !== null && shape.test(saved) ? saved : null;
}

/** Calls back when another tab changes what's saved. */
function onChange(callback: () => void): () => void {
  window.addEventListener("storage", callback);
  return () => window.removeEventListener("storage", callback);
}

// Both are null for someone else's reel, and while the page is drawn on the server.

/** The film this reel was cut from. */
export function useFilmOf(reelId: string): string | null {
  return useSyncExternalStore(
    onChange,
    () => read(filmKey(reelId), FILM_ID),
    () => null,
  );
}

/** Where the unblurred reel is (a path on the API), if the public one is blurred. */
export function useOriginalOf(reelId: string): string | null {
  return useSyncExternalStore(
    onChange,
    () => read(originalKey(reelId), ORIGINAL),
    () => null,
  );
}
