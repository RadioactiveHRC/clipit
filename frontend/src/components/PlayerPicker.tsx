"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  describeError,
  getFrame,
  getVideo,
  saveSelection,
  type FrameDetections,
  type Selection,
  type VideoMeta,
} from "@/lib/api";
import { BoxThumbnail, FrameWithBoxes } from "@/components/FrameWithBoxes";

// We look 2 seconds in first, because frame 0 is often a black fade-in or a title card.
const FIRST_LOOK_T = 2;
const STEP_SECONDS = 5;

/** 83.4 -> "1:23" */
function formatClock(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

const buttonBase =
  "rounded-lg px-4 py-2 text-sm font-semibold transition focus-visible:ring-4 focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50";
const primaryButton = `${buttonBase} bg-emerald-600 text-white hover:bg-emerald-700 focus-visible:ring-emerald-300`;
const secondaryButton = `${buttonBase} border border-slate-300 bg-white text-slate-800 hover:bg-slate-50 focus-visible:ring-emerald-300`;

/** Grey placeholder shaped like the frame, shown while the server finds people. */
export function PickerSkeleton({ aspect = "16 / 9" }: { aspect?: string }) {
  return (
    <div role="status" className="flex flex-col gap-3">
      <div className="w-full animate-pulse rounded-xl bg-slate-200" style={{ aspectRatio: aspect }} />
      <p className="text-sm text-slate-600">
        Finding players… The first look can take a few seconds while the AI model downloads and warms up on this
        computer&apos;s CPU.
      </p>
    </div>
  );
}

export default function PlayerPicker() {
  const { id: videoId } = useParams<{ id: string }>();

  const [video, setVideo] = useState<VideoMeta | null>(null);
  const [fatalError, setFatalError] = useState<string | null>(null);
  const [frame, setFrame] = useState<FrameDetections | null>(null);
  const [frameLoading, setFrameLoading] = useState(true);
  const [frameError, setFrameError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [timeText, setTimeText] = useState(String(FIRST_LOOK_T)); // what's typed in the seconds box
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [saved, setSaved] = useState<Selection | null>(null);

  // Numbers each frame request, so a slow old answer can never replace a newer one.
  const frameRequest = useRef(0);

  const loadFrame = useCallback(
    async (t: number) => {
      const ticket = ++frameRequest.current;
      setFrameLoading(true);
      setFrameError(null);
      try {
        const next = await getFrame(videoId, t);
        if (ticket !== frameRequest.current) return;
        setFrame(next);
        setTimeText(String(next.t)); // show the time the server really used
      } catch (err) {
        if (ticket === frameRequest.current) setFrameError(describeError(err));
      } finally {
        if (ticket === frameRequest.current) setFrameLoading(false);
      }
    },
    [videoId],
  );

  // On first load: fetch the video's info, then the first frame to pick from.
  useEffect(() => {
    let cancelled = false;
    async function start() {
      let meta: VideoMeta;
      try {
        meta = await getVideo(videoId);
      } catch (err) {
        if (!cancelled) {
          setFatalError(describeError(err));
          setFrameLoading(false);
        }
        return;
      }
      if (cancelled) return;
      setVideo(meta);
      setSaved(meta.selection);
      setSelectedId(meta.selection?.box.id ?? null);
      // If they already picked someone, reopen that exact moment.
      const firstT = meta.selection?.t ?? FIRST_LOOK_T;
      setTimeText(String(firstT));
      await loadFrame(firstT);
    }
    void start();
    return () => {
      cancelled = true;
    };
  }, [videoId, loadFrame]);

  const typedT = Number.parseFloat(timeText);
  const requestedT = Number.isFinite(typedT) ? typedT : 0;

  function lookAt(t: number) {
    if (!video) return;
    const clamped = Math.round(Math.min(Math.max(t, 0), video.duration) * 10) / 10;
    setTimeText(String(clamped));
    setSelectedId(null); // a box number means nothing in a different frame
    setSaveError(null);
    void loadFrame(clamped);
  }

  async function confirmSelection() {
    if (!frame || selectedId === null) return;
    setSaving(true);
    setSaveError(null);
    try {
      const meta = await saveSelection(videoId, frame.t, selectedId);
      setVideo(meta);
      setSaved(meta.selection);
    } catch (err) {
      setSaveError(describeError(err));
    } finally {
      setSaving(false);
    }
  }

  if (fatalError) {
    return (
      <div role="alert" className="flex flex-col gap-3 rounded-xl border border-red-200 bg-red-50 p-5 text-red-900">
        <h2 className="text-lg font-semibold">We couldn&apos;t open this video.</h2>
        <p>{fatalError}</p>
        <div className="flex flex-wrap gap-3">
          <button type="button" className={secondaryButton} onClick={() => window.location.reload()}>
            Try again
          </button>
          <Link href="/upload" className={primaryButton}>
            Upload a video
          </Link>
        </div>
      </div>
    );
  }

  if (!video) return <PickerSkeleton />;

  const aspect = `${video.width} / ${video.height}`;
  const currentT = frame?.t ?? requestedT;
  // The server's latest frame: 0.05 s before the end, rounded DOWN to 0.1 s (14.9 for a 15 s video).
  const lastT = Math.floor(Math.max(0, video.duration - 0.05) * 10) / 10;

  return (
    <div className="flex flex-col gap-6">
      <VideoFacts video={video} />

      {saved ? (
        <SuccessCard
          frame={frame && frame.t === saved.t ? frame : null}
          selection={saved}
          onPickAgain={() => setSaved(null)}
        />
      ) : (
        <>
          <section aria-label="Frame to pick from" className="flex flex-col gap-3">
            {frameLoading ? (
              <PickerSkeleton aspect={aspect} />
            ) : frameError ? (
              <div role="alert" className="flex flex-col gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-red-900">
                <p>{frameError}</p>
                <button type="button" className={`${secondaryButton} w-fit`} onClick={() => lookAt(requestedT)}>
                  Try again
                </button>
              </div>
            ) : frame ? (
              <>
                <FrameWithBoxes
                  frame={frame}
                  alt={`Frame at ${formatClock(frame.t)} from ${video.filename}`}
                  selectedId={selectedId}
                  onSelect={setSelectedId}
                />
                <PickBar
                  frame={frame}
                  timeLabel={formatClock(frame.t)}
                  selectedId={selectedId}
                  saving={saving}
                  onConfirm={confirmSelection}
                />
                {saveError && (
                  <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800">
                    {saveError}
                  </p>
                )}
              </>
            ) : null}
          </section>

          <form
            aria-labelledby="moment-heading"
            className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
            onSubmit={(e) => {
              e.preventDefault(); // pressing Enter in the seconds box loads that moment
              lookAt(requestedT);
            }}
          >
            <div>
              <h2 id="moment-heading" className="font-semibold text-slate-900">
                Don&apos;t see yourself?
              </h2>
              <p className="text-sm text-slate-600">Jump to a moment when you&apos;re clearly in the shot.</p>
            </div>
            <label htmlFor="moment-slider" className="flex justify-between text-sm text-slate-700">
              <span>Moment in the video</span>
              <span className="font-mono">
                {formatClock(requestedT)} / {formatClock(video.duration)}
              </span>
            </label>
            <input
              id="moment-slider"
              type="range"
              min={0}
              max={video.duration}
              step={0.1}
              value={Math.min(requestedT, video.duration)}
              aria-valuetext={formatClock(requestedT)}
              onChange={(e) => setTimeText(e.target.value)}
              className="w-full accent-emerald-600"
            />
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                className={secondaryButton}
                disabled={frameLoading || currentT <= 0}
                onClick={() => lookAt(currentT - STEP_SECONDS)}
                aria-label={`Back ${STEP_SECONDS} seconds`}
              >
                − {STEP_SECONDS} s
              </button>
              <label className="flex items-center gap-2 text-sm text-slate-700">
                Seconds
                <input
                  type="number"
                  min={0}
                  max={video.duration}
                  step={0.1}
                  inputMode="decimal"
                  value={timeText}
                  onChange={(e) => setTimeText(e.target.value)}
                  className="w-24 rounded-md border border-slate-300 px-2 py-1.5 font-mono focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
                />
              </label>
              <button type="submit" className={primaryButton} disabled={frameLoading}>
                Look at this moment
              </button>
              <button
                type="button"
                className={secondaryButton}
                disabled={frameLoading || currentT >= lastT}
                onClick={() => lookAt(currentT + STEP_SECONDS)}
                aria-label={`Forward ${STEP_SECONDS} seconds`}
              >
                + {STEP_SECONDS} s
              </button>
            </div>
          </form>
        </>
      )}
    </div>
  );
}

function VideoFacts({ video }: { video: VideoMeta }) {
  return (
    <section aria-label="About this video" className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <dl className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm sm:grid-cols-4">
        <div className="col-span-2 min-w-0 sm:col-span-1">
          <dt className="text-slate-500">File</dt>
          <dd className="truncate font-medium text-slate-900" title={video.filename}>
            {video.filename}
          </dd>
        </div>
        <div>
          <dt className="text-slate-500">Fingerprint</dt>
          <dd className="font-mono font-medium text-slate-900" title={`SHA-256: ${video.sha256}`}>
            {video.sha256.slice(0, 12)}
          </dd>
        </div>
        <div>
          <dt className="text-slate-500">Length</dt>
          <dd className="font-medium text-slate-900">{formatClock(video.duration)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Resolution</dt>
          <dd className="font-medium text-slate-900">
            {video.width}×{video.height}
          </dd>
        </div>
      </dl>
      <p className="mt-3 text-xs text-slate-500">
        The fingerprint is the start of the file&apos;s SHA-256 hash. Change a single byte of the video and it
        changes completely, which is how clips will be checked against the original later.
      </p>
    </section>
  );
}

type PickBarProps = {
  frame: FrameDetections;
  timeLabel: string;
  selectedId: number | null;
  saving: boolean;
  onConfirm: () => void;
};

/** The line under the frame: what to do next, and the "That's me" button. */
function PickBar({ frame, timeLabel, selectedId, saving, onConfirm }: PickBarProps) {
  const count = frame.boxes.length;
  if (count === 0) {
    return (
      <p role="status" className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
        We couldn&apos;t find anyone at {timeLabel}. Try another moment below.
      </p>
    );
  }
  return (
    <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
      <p aria-live="polite" className="text-sm text-slate-700">
        {selectedId === null
          ? `We found ${count} ${count === 1 ? "person" : "people"} at ${timeLabel}. Tap the box around you.`
          : `Person ${selectedId + 1} selected. Is that you?`}
      </p>
      <button
        type="button"
        className={`${primaryButton} px-6 py-3 text-base`}
        disabled={selectedId === null || saving}
        onClick={onConfirm}
      >
        {saving ? "Saving…" : "That's me"}
      </button>
    </div>
  );
}

type SuccessCardProps = {
  frame: FrameDetections | null; // the frame the pick was made on, once it has loaded
  selection: Selection;
  onPickAgain: () => void;
};

function SuccessCard({ frame, selection, onPickAgain }: SuccessCardProps) {
  return (
    <section
      aria-live="polite"
      className="flex flex-col items-center gap-5 rounded-2xl border border-emerald-200 bg-emerald-50 p-6 text-center sm:flex-row sm:text-left"
    >
      {frame ? (
        <BoxThumbnail frame={frame} box={selection.box} />
      ) : (
        <div className="h-48 w-24 shrink-0 animate-pulse rounded-lg bg-emerald-100" aria-hidden="true" />
      )}
      <div className="flex flex-col gap-3">
        <h2 className="text-2xl font-bold tracking-tight text-emerald-900">Got it. Tracking comes next.</h2>
        <p className="text-emerald-900/80">
          You picked this player at {formatClock(selection.t)}. Next, ClipIt will follow them through the whole
          game and find their biggest plays.
        </p>
        <div className="flex flex-wrap justify-center gap-3 sm:justify-start">
          <button type="button" className={secondaryButton} onClick={onPickAgain}>
            Pick someone else
          </button>
          <Link href="/upload" className={secondaryButton}>
            Upload another video
          </Link>
        </div>
      </div>
    </section>
  );
}
