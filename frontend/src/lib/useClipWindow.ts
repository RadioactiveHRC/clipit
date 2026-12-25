"use client";

import { useEffect, type RefObject } from "react";

// Where we park the video when it stops. Half a frame at 30 fps is about 0.017 s, so 0.015 s before
// the end lands inside the clip's LAST frame instead of on the first frame of the next clip.
const END_GUARD = 0.015;
// Small slack for "is it before the start?", because browsers round currentTime a little.
const START_SLACK = 0.05;
// A frame that starts this close to the end already belongs to the next clip (times are rounded).
const END_SLACK = 0.005;

/**
 * Make a <video> of the WHOLE reel behave like a video of just one clip.
 *
 * Why: the verify page shows each clip next to the matching piece of the full game film. We don't
 * want a second file for every clip, so we play the reel itself between `start` and `end`:
 * - it starts at `start` once the browser knows the video's length,
 * - it pauses ON the clip's last frame, so the next clip's first frame never flashes up,
 * - pressing play at the end plays the clip again from `start`,
 * - dragging the timeline outside the clip snaps back inside it.
 */
export function useClipWindow(videoRef: RefObject<HTMLVideoElement | null>, start: number, end: number) {
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    const lastFrame = Math.max(start, end - END_GUARD);
    // Most browsers tell us about every video frame they show. The rest only give us screen refreshes.
    const perFrame = "requestVideoFrameCallback" in video;
    let request = 0;
    let frameLength = 1 / 30; // seconds per video frame; measured while it plays
    let previous: { mediaTime: number; presentedFrames: number } | null = null;
    let lastRefresh = 0;

    // Arrow functions (not `function` declarations) so TypeScript remembers `video` isn't null here.
    const outside = () => video.currentTime < start - START_SLACK || video.currentTime > end;

    const goToStart = () => {
      if (video.currentTime < start - START_SLACK) video.currentTime = start;
    };

    const stopAtLastFrame = () => {
      video.pause();
      video.currentTime = lastFrame;
    };

    // Called with every frame the browser shows, and its time in the video (mediaTime). If the NEXT
    // frame would start at the clip's end, this one is the clip's last: stop now, while it's on screen.
    const onFrame = (_now: number, frame: VideoFrameCallbackMetadata) => {
      if (previous && frame.presentedFrames > previous.presentedFrames && frame.mediaTime > previous.mediaTime) {
        frameLength = (frame.mediaTime - previous.mediaTime) / (frame.presentedFrames - previous.presentedFrames);
      }
      previous = { mediaTime: frame.mediaTime, presentedFrames: frame.presentedFrames };
      if (frame.mediaTime + frameLength >= end - END_SLACK) return stopAtLastFrame();
      request = video.requestVideoFrameCallback(onFrame);
    };

    // Without per-frame calls: look at the time every screen refresh (about 60 times a second; the
    // "timeupdate" event only comes about 4 times a second). Stop two refreshes early, because by the
    // next look the next clip may already be showing. Stopping a little early is fine: we then show
    // the clip's last frame.
    const onRefresh = (now: number) => {
      const step = lastRefresh ? ((now - lastRefresh) / 1000) * video.playbackRate : 1 / 60;
      lastRefresh = now;
      if (video.currentTime + 2 * step >= lastFrame) return stopAtLastFrame();
      request = window.requestAnimationFrame(onRefresh);
    };

    // A browser tab in the background gets neither of the above, but still hears where the video is
    // a few times a second ("timeupdate"). Nobody sees the next clip there; stop so it doesn't play on.
    const onTimeUpdate = () => {
      if (!video.paused && video.currentTime >= lastFrame) stopAtLastFrame();
    };

    const stopWatching = () => {
      if (perFrame) video.cancelVideoFrameCallback(request);
      else window.cancelAnimationFrame(request);
    };

    const onPlay = () => {
      if (video.currentTime >= lastFrame || outside()) video.currentTime = start; // replay the clip
      stopWatching();
      previous = null;
      lastRefresh = 0;
      request = perFrame ? video.requestVideoFrameCallback(onFrame) : window.requestAnimationFrame(onRefresh);
    };

    const onSeeking = () => {
      if (outside()) video.currentTime = video.currentTime < start ? start : lastFrame;
    };

    // The metadata may already be loaded (for example after coming back to this page).
    if (video.readyState >= HTMLMediaElement.HAVE_METADATA) goToStart();
    video.addEventListener("loadedmetadata", goToStart);
    video.addEventListener("play", onPlay);
    video.addEventListener("pause", stopWatching);
    video.addEventListener("ended", stopWatching);
    video.addEventListener("seeking", onSeeking);
    video.addEventListener("timeupdate", onTimeUpdate);
    return () => {
      stopWatching();
      video.removeEventListener("loadedmetadata", goToStart);
      video.removeEventListener("play", onPlay);
      video.removeEventListener("pause", stopWatching);
      video.removeEventListener("ended", stopWatching);
      video.removeEventListener("seeking", onSeeking);
      video.removeEventListener("timeupdate", onTimeUpdate);
    };
  }, [videoRef, start, end]);
}
