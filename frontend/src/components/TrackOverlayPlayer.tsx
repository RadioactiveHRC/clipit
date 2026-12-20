"use client";

import { useEffect, useEffectEvent, useRef, useState, type ReactNode, type RefObject } from "react";
import type { Track } from "@/lib/api";
import { boxAt, contentRect } from "@/lib/trackMath";
import { usePauseWhenHidden } from "@/lib/usePauseWhenHidden";

// Box colors on the video. Bright shades, because they sit on top of a busy court or field.
const FOUND_COLOR = "#34d399"; // emerald-400: the tracker (or you) is sure this is you
const REACQUIRED_COLOR = "#fb923c"; // orange-400: we lost you and found you again by jersey color
const LABEL_TEXT_COLOR = "#052e16"; // dark green, readable on both colors

/**
 * Draw the followed player's box for the video's current moment.
 * The canvas covers the whole <video> element, but the picture may have black bars,
 * so we first work out where the picture really is (contentRect).
 */
function drawTrack(canvas: HTMLCanvasElement, video: HTMLVideoElement, track: Track, hideBox: boolean) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  // Give the canvas one pixel per screen pixel, so lines stay sharp on retina screens.
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth;
  const cssH = canvas.clientHeight;
  const pixelW = Math.round(cssW * dpr);
  const pixelH = Math.round(cssH * dpr);
  if (canvas.width !== pixelW || canvas.height !== pixelH) {
    canvas.width = pixelW;
    canvas.height = pixelH;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); // from here on we draw in CSS pixels
  ctx.clearRect(0, 0, cssW, cssH);
  if (hideBox) return;

  const hit = boxAt(track.points, video.currentTime, 1 / track.sample_fps);
  if (!hit) return; // "lost" moments draw nothing

  const picture = contentRect(cssW, cssH, video.videoWidth || track.width, video.videoHeight || track.height);
  const scaleX = picture.width / track.width;
  const scaleY = picture.height / track.height;
  const [x1, y1, x2, y2] = hit.box;
  const x = picture.left + x1 * scaleX;
  const y = picture.top + y1 * scaleY;
  const w = (x2 - x1) * scaleX;
  const h = (y2 - y1) * scaleY;
  const color = hit.source === "reacquired" ? REACQUIRED_COLOR : FOUND_COLOR;

  // A dark line under the colored one keeps the box visible on a bright floor.
  ctx.lineWidth = 6;
  ctx.strokeStyle = "rgba(0, 0, 0, 0.55)";
  ctx.strokeRect(x, y, w, h);
  ctx.lineWidth = 3;
  ctx.strokeStyle = color;
  ctx.strokeRect(x, y, w, h);

  // The "YOU" tag sits above the box, or just inside it when the box touches the top edge.
  ctx.font = "bold 13px ui-sans-serif, system-ui, sans-serif";
  const label = "YOU";
  const tagW = ctx.measureText(label).width + 10;
  const tagH = 18;
  const tagX = x - 1.5;
  const tagY = y - tagH >= picture.top ? y - tagH : y;
  ctx.fillStyle = color;
  ctx.fillRect(tagX, tagY, tagW, tagH);
  ctx.fillStyle = LABEL_TEXT_COLOR;
  ctx.textBaseline = "middle";
  ctx.fillText(label, tagX + 5, tagY + tagH / 2 + 1);
}

type TrackOverlayPlayerProps = {
  src: string;
  track: Track;
  videoRef: RefObject<HTMLVideoElement | null>; // the parent uses it to pause and seek
  hideBox?: boolean; // true while you're picking a person, so two kinds of boxes don't mix
  overlay?: ReactNode; // a clickable layer placed exactly over the picture (not the black bars)
  onTimeChange?: (t: number) => void;
  onPlay?: () => void;
};

/** The game film with the followed player boxed on top, drawn on a <canvas>. */
export function TrackOverlayPlayer({
  src,
  track,
  videoRef,
  hideBox = false,
  overlay,
  onTimeChange,
  onPlay,
}: TrackOverlayPlayerProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  // The <video> element's size on screen, and the film's own size. Used to place `overlay`.
  const [layout, setLayout] = useState({ elementW: 0, elementH: 0, videoW: track.width, videoH: track.height });
  // useEffectEvent: always call the parent's newest callbacks without re-attaching listeners.
  const reportTime = useEffectEvent((t: number) => onTimeChange?.(t));
  const reportPlay = useEffectEvent(() => onPlay?.());
  usePauseWhenHidden(videoRef);

  // Keep `layout` up to date when the window resizes or the film's real size becomes known.
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    const measure = () =>
      setLayout({
        elementW: video.clientWidth,
        elementH: video.clientHeight,
        videoW: video.videoWidth || track.width,
        videoH: video.videoHeight || track.height,
      });
    const observer = new ResizeObserver(measure); // it also measures once right away
    observer.observe(video);
    video.addEventListener("loadedmetadata", measure);
    return () => {
      observer.disconnect();
      video.removeEventListener("loadedmetadata", measure);
    };
  }, [videoRef, track.width, track.height]);

  // Redraw the box: every animation frame while playing, once after a pause, seek or resize.
  useEffect(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;
    let frameId = 0;

    const draw = () => drawTrack(canvas, video, track, hideBox);
    const loop = () => {
      draw();
      if (!video.paused && !video.ended) frameId = requestAnimationFrame(loop);
    };
    const handlePlay = () => {
      cancelAnimationFrame(frameId); // never run two loops at once
      loop();
      reportPlay();
    };
    const handleTime = () => {
      reportTime(video.currentTime);
      if (video.paused) draw(); // while playing, the loop is already drawing
    };

    video.addEventListener("play", handlePlay);
    video.addEventListener("pause", draw);
    video.addEventListener("seeked", handleTime);
    video.addEventListener("timeupdate", handleTime);
    video.addEventListener("loadeddata", draw);
    // Start right away too: the track may have changed while the video was already playing.
    if (video.paused) draw();
    else loop();

    return () => {
      cancelAnimationFrame(frameId);
      video.removeEventListener("play", handlePlay);
      video.removeEventListener("pause", draw);
      video.removeEventListener("seeked", handleTime);
      video.removeEventListener("timeupdate", handleTime);
      video.removeEventListener("loadeddata", draw);
    };
  }, [videoRef, track, hideBox, layout]);

  const picture = contentRect(layout.elementW, layout.elementH, layout.videoW, layout.videoH);

  return (
    <div className="relative overflow-hidden rounded-xl bg-black shadow-sm">
      <video
        ref={videoRef}
        src={src}
        controls
        playsInline // phones play it inside the page instead of jumping to full screen
        preload="metadata"
        className="block max-h-[70vh] w-full bg-black"
        // Reserve the right shape before the file loads, so the page doesn't jump.
        style={{ aspectRatio: `${track.width} / ${track.height}` }}
      >
        Your browser can&apos;t play this video.
      </video>
      {/* pointer-events-none lets clicks reach the video's own play and seek controls. */}
      <canvas ref={canvasRef} aria-hidden="true" className="pointer-events-none absolute inset-0 h-full w-full" />
      {overlay && layout.elementW > 0 && (
        <div
          className="pointer-events-none absolute"
          style={{ left: picture.left, top: picture.top, width: picture.width, height: picture.height }}
        >
          {overlay}
        </div>
      )}
    </div>
  );
}
