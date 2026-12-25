// Which game film each of YOUR reels came from, remembered in this browser only.
//
// The reel page needs it for "Back to your plays". It must not be in the page's address: people share
// a reel by copying the address bar, and whoever has the film's id can open the whole game.

import { useSyncExternalStore } from "react";

const FILM_ID = /^[0-9a-f]{12}$/; // game film ids are 12 lowercase hex characters

const storageKey = (reelId: string) => `clipit:film-of:${reelId}`;

/** Called wherever the owner makes a reel or sees it in their list. */
export function rememberFilm(reelId: string, videoId: string): void {
  try {
    window.localStorage.setItem(storageKey(reelId), videoId);
  } catch {
    // Private browsing or full storage: the reel page just won't have its "Back to your plays" link.
  }
}

function readFilm(reelId: string): string | null {
  try {
    const saved = window.localStorage.getItem(storageKey(reelId));
    return saved !== null && FILM_ID.test(saved) ? saved : null;
  } catch {
    return null;
  }
}

/** Calls back when another tab changes what's saved. */
function onChange(callback: () => void): () => void {
  window.addEventListener("storage", callback);
  return () => window.removeEventListener("storage", callback);
}

/** The film this reel was cut from, or null (someone else's reel, or a page drawn on the server). */
export function useFilmOf(reelId: string): string | null {
  return useSyncExternalStore(
    onChange,
    () => readFilm(reelId),
    () => null,
  );
}
