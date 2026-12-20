"use client";

import type { CSSProperties } from "react";
import type { Box, FrameDetections } from "@/lib/api";

function area(box: Box): number {
  return (box.x2 - box.x1) * (box.y2 - box.y1);
}

/**
 * Turn a box in video pixels into CSS percentages of the frame. Percentages
 * (not pixels) keep the box glued to the player at any screen width.
 */
function boxStyle(box: Box, width: number, height: number): CSSProperties {
  const x1 = Math.min(Math.max(box.x1, 0), width);
  const x2 = Math.min(Math.max(box.x2, 0), width);
  const y1 = Math.min(Math.max(box.y1, 0), height);
  const y2 = Math.min(Math.max(box.y2, 0), height);
  return {
    left: `${(x1 / width) * 100}%`,
    top: `${(y1 / height) * 100}%`,
    width: `${((x2 - x1) / width) * 100}%`,
    height: `${((y2 - y1) / height) * 100}%`,
  };
}

type PeopleButtonsProps = {
  boxes: Box[];
  width: number; // the frame's size in video pixels, so boxes can be turned into percentages
  height: number;
  selectedId: number | null;
  onSelect: (boxId: number) => void;
  disabled?: boolean;
};

/**
 * One clickable button over each person. Put it inside any element that has the frame's
 * exact shape (an image, or the picture area of a paused video) and the boxes line up.
 */
export function PeopleButtons({ boxes, width, height, selectedId, onSelect, disabled = false }: PeopleButtonsProps) {
  // Draw big boxes first, so small boxes end up on top and can still be clicked
  // when a far-away player stands "inside" a closer player's box.
  const people = [...boxes].sort((a, b) => area(b) - area(a));

  return people.map((box) => {
    const isSelected = box.id === selectedId;
    const dimmed = selectedId !== null && !isSelected;
    return (
      <button
        key={box.id}
        type="button"
        disabled={disabled}
        aria-pressed={isSelected}
        aria-label={`Person ${box.id + 1} (${Math.round(box.conf * 100)}% sure)`}
        title={`Person ${box.id + 1}`}
        onClick={() => onSelect(box.id)}
        style={boxStyle(box, width, height)}
        className={[
          // pointer-events-auto: still clickable when the layer around it lets clicks pass through.
          "pointer-events-auto absolute rounded-sm border-2 transition disabled:cursor-wait",
          // An invisible margin around each box makes tiny far-away players easier to tap on a phone.
          "before:absolute before:-inset-2",
          "focus-visible:ring-4 focus-visible:ring-amber-300 focus-visible:outline-none",
          isSelected
            ? "z-10 border-emerald-400 bg-emerald-400/25 shadow-[0_0_0_2px_rgba(6,78,59,0.8)]"
            : "border-white/90 shadow-[0_0_0_1px_rgba(0,0,0,0.6)] hover:bg-white/20",
          dimmed ? "opacity-50" : "",
        ].join(" ")}
      >
        <span
          aria-hidden="true"
          className={`absolute top-0 left-0 rounded-br px-1 text-[10px] leading-4 font-bold ${
            isSelected ? "bg-emerald-400 text-emerald-950" : "bg-black/70 text-white"
          }`}
        >
          {box.id + 1}
        </span>
      </button>
    );
  });
}

type FrameWithBoxesProps = {
  frame: FrameDetections;
  alt: string;
  selectedId: number | null;
  onSelect: (boxId: number) => void;
};

/** The frame image with one clickable button drawn over each person the detector found. */
export function FrameWithBoxes({ frame, alt, selectedId, onSelect }: FrameWithBoxesProps) {
  return (
    <div
      className="relative w-full overflow-hidden rounded-xl bg-slate-900 shadow-sm"
      // Same shape as the video, so the image and the percentage boxes line up exactly.
      style={{ aspectRatio: `${frame.width} / ${frame.height}` }}
    >
      {/* eslint-disable-next-line @next/next/no-img-element -- the frame comes from our own API at runtime; next/image would only add host config */}
      <img src={frame.image_url} alt={alt} className="absolute inset-0 h-full w-full" />
      <PeopleButtons
        boxes={frame.boxes}
        width={frame.width}
        height={frame.height}
        selectedId={selectedId}
        onSelect={onSelect}
      />
    </div>
  );
}

/** A close-up of one box, cut out of the frame with CSS (no extra image request). */
export function BoxThumbnail({ frame, box }: { frame: FrameDetections; box: Box }) {
  // Pad the crop a little so you can see the court around the player.
  const padX = (box.x2 - box.x1) * 0.25;
  const padY = (box.y2 - box.y1) * 0.15;
  const x1 = Math.max(0, box.x1 - padX);
  const y1 = Math.max(0, box.y1 - padY);
  const x2 = Math.min(frame.width, box.x2 + padX);
  const y2 = Math.min(frame.height, box.y2 + padY);

  // scale = screen pixels per video pixel. Fit the crop inside 240 x 192.
  const scale = Math.min(192 / (y2 - y1), 240 / (x2 - x1));

  return (
    <div
      className="relative shrink-0 overflow-hidden rounded-lg bg-slate-900 ring-4 ring-emerald-500"
      style={{ width: (x2 - x1) * scale, height: (y2 - y1) * scale }}
    >
      {/* eslint-disable-next-line @next/next/no-img-element -- same API frame as above, shifted so only the player shows */}
      <img
        src={frame.image_url}
        alt="Close-up of the player you picked"
        className="absolute max-w-none"
        style={{ width: frame.width * scale, height: frame.height * scale, left: -x1 * scale, top: -y1 * scale }}
      />
    </div>
  );
}
