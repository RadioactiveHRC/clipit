"use client";

import { useLayoutEffect, type RefObject } from "react";

/**
 * Pause a <video> when Next.js hides this page.
 *
 * Why: Next keeps the last few pages alive but hidden (React's <Activity>) so going Back is instant.
 * A hidden <video> keeps playing its SOUND, so a reel could keep cheering from a page you already left.
 * React runs layout-effect cleanups right when it hides a page, which is the moment to pause.
 * (It also runs when the video leaves the page for good, and pausing then is harmless.)
 */
export function usePauseWhenHidden(videoRef: RefObject<HTMLVideoElement | null>) {
  useLayoutEffect(() => {
    // Use this hook in the component that always renders the <video>, so it exists by now.
    const video = videoRef.current;
    return () => video?.pause();
  }, [videoRef]);
}
