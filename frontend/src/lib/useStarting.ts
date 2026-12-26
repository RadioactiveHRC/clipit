"use client";

import { useLayoutEffect, useState } from "react";

/**
 * Is a button busy starting something that opens the next page? It stays "Starting…" until that page appears.
 *
 * Why not just useState: Next keeps the page you left alive but hidden, so when you came back the button
 * would still say "Starting…" and never work again. React runs layout-effect cleanups right when it hides
 * a page (see usePauseWhenHidden too), so that is where we switch it off.
 */
export function useStarting(): [boolean, (starting: boolean) => void] {
  const [starting, setStarting] = useState(false);
  useLayoutEffect(() => () => setStarting(false), []);
  return [starting, setStarting];
}
