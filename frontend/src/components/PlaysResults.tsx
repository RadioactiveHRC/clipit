"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import {
  describeError,
  sourceUrl,
  updatePlay,
  type Play,
  type PlayChange,
  type PlayStatus,
  type Plays,
  type Track,
  type VideoMeta,
} from "@/lib/api";
import { formatClock } from "@/lib/format";
import { moveInOrder, nudgeTrim, reelPlays, type TrimEdge } from "@/lib/playsMath";
import { GameEnergyChart } from "@/components/GameEnergyChart";
import { PlayCard } from "@/components/PlayCard";
import { ReelBuilder } from "@/components/ReelBuilder";
import { ReelList } from "@/components/ReelList";
import { TrackOverlayPlayer } from "@/components/TrackOverlayPlayer";
import { primaryButton, secondaryButton } from "@/components/buttonStyles";

type Filter = "all" | "kept" | "skipped";
const FILTERS: { value: Filter; label: string; matches: (status: PlayStatus) => boolean }[] = [
  { value: "all", label: "All", matches: () => true },
  { value: "kept", label: "Kept", matches: (status) => status === "approved" },
  { value: "skipped", label: "Skipped", matches: (status) => status === "rejected" },
];

/** The play being previewed: the video plays from start and stops by itself at end. */
type PreviewRange = { id: string; start: number; end: number };

type PlaysResultsProps = {
  videoId: string;
  video: VideoMeta;
  track: Track;
  initial: Plays;
  finding: boolean; // "Find plays again" was pressed and is starting
  onFindAgain: () => void;
};

/** Everything on the plays page once plays are found: preview, chart, play cards, and the reel builder. */
export function PlaysResults({ videoId, video, track, initial, finding, onFindAgain }: PlaysResultsProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [plays, setPlays] = useState<Play[]>(initial.plays);
  const [saving, setSaving] = useState<Record<string, boolean>>({});
  const [errors, setErrors] = useState<Record<string, string | null>>({});
  const [filter, setFilter] = useState<Filter>("all");
  const [currentTime, setCurrentTime] = useState(0);
  const [previewId, setPreviewId] = useState<string | null>(null);
  const [customOrder, setCustomOrder] = useState<string[] | null>(null); // null = best first
  // Refs, not state, because the video's event listeners need the newest values right away.
  const previewRef = useRef<PreviewRange | null>(null);
  const inFlight = useRef(new Set<string>()); // plays with a change on its way to the server

  const reel = reelPlays(plays, customOrder);
  const shown = plays.filter((play) => FILTERS.find((f) => f.value === filter)!.matches(play.status));

  function stopPreview() {
    previewRef.current = null;
    setPreviewId(null);
  }

  // While a preview plays, check every animation frame (about 60 times a second) whether we reached
  // the play's end. The video's own timeupdate event only fires about 4 times a second: too late.
  useEffect(() => {
    const player = videoRef.current;
    if (!player || previewId === null) return;
    let frameId = 0;
    const end = () => {
      previewRef.current = null;
      setPreviewId(null);
    };
    const tick = () => {
      const range = previewRef.current;
      if (!range) return;
      if (player.currentTime >= range.end) {
        player.pause(); // the pause listener below ends the preview
        return;
      }
      frameId = requestAnimationFrame(tick);
    };
    // Pausing, or jumping somewhere outside the play, means you're done previewing.
    const handleSeeked = () => {
      const range = previewRef.current;
      if (range && (player.currentTime < range.start - 0.3 || player.currentTime > range.end + 0.1)) end();
    };
    player.addEventListener("pause", end);
    player.addEventListener("ended", end);
    player.addEventListener("seeked", handleSeeked);
    frameId = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frameId);
      player.removeEventListener("pause", end);
      player.removeEventListener("ended", end);
      player.removeEventListener("seeked", handleSeeked);
    };
  }, [previewId]);

  function seek(t: number) {
    const player = videoRef.current;
    if (!player) return;
    player.currentTime = Math.min(Math.max(t, 0), video.duration);
    setCurrentTime(player.currentTime); // move the playhead now, without waiting for the video
  }

  function togglePreview(play: Play) {
    const player = videoRef.current;
    if (!player) return;
    if (previewRef.current?.id === play.id) {
      player.pause();
      stopPreview();
      return;
    }
    previewRef.current = { id: play.id, start: play.start, end: play.end };
    setPreviewId(play.id);
    seek(play.start);
    player.play().catch(stopPreview); // e.g. the file couldn't load
    // Bring the player into view if you pressed Preview far down the page.
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    player.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "nearest" });
  }

  function replacePlay(next: Play) {
    setPlays((list) => list.map((play) => (play.id === next.id ? next : play)));
    // A trim while previewing moves where the preview stops.
    if (previewRef.current?.id === next.id) previewRef.current = { id: next.id, start: next.start, end: next.end };
  }

  function setError(id: string, message: string | null) {
    setErrors((current) => ({ ...current, [id]: message }));
  }

  /**
   * Optimistic update: show the change right away, then tell the server. If the server says no,
   * put the play back the way it was and show why. One change per play at a time.
   */
  async function savePlay(play: Play, change: PlayChange) {
    if (inFlight.current.has(play.id)) return;
    inFlight.current.add(play.id);
    setSaving((current) => ({ ...current, [play.id]: true }));
    setError(play.id, null);
    replacePlay({ ...play, ...change });
    try {
      replacePlay(await updatePlay(videoId, play.id, change));
    } catch (err) {
      replacePlay(play); // roll back
      setError(play.id, describeError(err));
    } finally {
      inFlight.current.delete(play.id);
      setSaving((current) => ({ ...current, [play.id]: false }));
    }
  }

  function trim(play: Play, edge: TrimEdge, delta: number) {
    const result = nudgeTrim(play, edge, delta, video.duration);
    if (!result.ok) {
      setError(play.id, result.message);
      return;
    }
    void savePlay(play, { start: result.start, end: result.end });
  }

  const counts: Record<Filter, number> = {
    all: plays.length,
    kept: plays.filter((p) => p.status === "approved").length,
    skipped: plays.filter((p) => p.status === "rejected").length,
  };
  const trackHref = `/videos/${encodeURIComponent(videoId)}/track`;

  return (
    <div className="flex flex-col gap-6">
      {initial.stale && (
        <section role="status" className="flex flex-col gap-3 rounded-xl border border-amber-300 bg-amber-50 p-4 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-sm text-amber-950">
            <strong>You fixed the track since these plays were found.</strong> Find them again so they follow the
            right player. Plays you kept or trimmed stay that way when they still match.
          </p>
          <button type="button" className={`${primaryButton} shrink-0`} disabled={finding} onClick={onFindAgain}>
            {finding ? "Starting…" : "Find plays again"}
          </button>
        </section>
      )}

      <section aria-label="Preview your plays" className="flex flex-col gap-2">
        <TrackOverlayPlayer src={sourceUrl(videoId)} track={track} videoRef={videoRef} onTimeChange={setCurrentTime} />
        <p className="text-sm text-slate-600">
          {previewId
            ? `Previewing play #${plays.find((p) => p.id === previewId)?.rank}. It stops by itself at the end.`
            : `The green box is you. Press Preview on a play to watch just that clip.`}
        </p>
      </section>

      <GameEnergyChart
        seconds={initial.seconds}
        plays={plays}
        hasAudio={initial.has_audio}
        weights={initial.weights}
        currentTime={currentTime}
        onSeek={seek}
      />

      <section aria-labelledby="plays-heading" className="flex flex-col gap-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 id="plays-heading" className="text-xl font-bold tracking-tight text-slate-900">
              Your plays, best first
            </h2>
            <p className="text-sm text-slate-600">
              We found {plays.length} {plays.length === 1 ? "play" : "plays"} in {formatClock(video.duration)} of film.
              Keep the ones you want in your reel and skip the rest.
            </p>
          </div>
          {plays.length > 0 && (
            <div role="group" aria-label="Show plays" className="inline-flex rounded-lg border border-slate-300 bg-white p-0.5">
              {FILTERS.map((f) => (
                <button
                  key={f.value}
                  type="button"
                  aria-pressed={filter === f.value}
                  onClick={() => setFilter(f.value)}
                  className={`rounded-md px-3 py-1.5 text-sm font-semibold focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none ${
                    filter === f.value ? "bg-slate-900 text-white" : "text-slate-700 hover:bg-slate-100"
                  }`}
                >
                  {f.label} ({counts[f.value]})
                </button>
              ))}
            </div>
          )}
        </div>

        {plays.length === 0 ? (
          <div className="flex flex-col items-start gap-3 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <p className="font-semibold text-slate-900">We didn&apos;t find any plays in this game.</p>
            <p className="text-sm text-slate-600">
              That usually means we couldn&apos;t see you for most of it. Check the track, fix it where the box is on
              someone else, then find plays again.
            </p>
            <div className="flex flex-wrap gap-3">
              <Link href={trackHref} className={secondaryButton}>
                Check your track
              </Link>
              <button type="button" className={primaryButton} disabled={finding} onClick={onFindAgain}>
                {finding ? "Starting…" : "Find plays again"}
              </button>
            </div>
          </div>
        ) : shown.length === 0 ? (
          <p className="rounded-xl border border-dashed border-slate-300 p-5 text-sm text-slate-600">
            {filter === "kept" ? "You haven't kept any plays yet." : "You haven't skipped any plays."}
          </p>
        ) : (
          <ul className="grid gap-4 lg:grid-cols-2">
            {shown.map((play) => (
              <li key={play.id}>
                <PlayCard
                  play={play}
                  hasAudio={initial.has_audio}
                  saving={Boolean(saving[play.id])}
                  error={errors[play.id] ?? null}
                  previewing={previewId === play.id}
                  onPreview={() => togglePreview(play)}
                  onStatus={(status) => void savePlay(play, { status })}
                  onTrim={(edge, delta) => trim(play, edge, delta)}
                  onReset={() => void savePlay(play, { start: play.original.start, end: play.original.end })}
                />
              </li>
            ))}
          </ul>
        )}
      </section>

      <ReelBuilder
        videoId={videoId}
        plays={reel}
        playsFoundAt={initial.created_at}
        onMove={(index, direction) => setCustomOrder(moveInOrder(reel.map((p) => p.id), index, direction))}
        onPreview={togglePreview}
      />

      <ReelList videoId={videoId} />
    </div>
  );
}
