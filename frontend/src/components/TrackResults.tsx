"use client";

import { useRef, useState } from "react";
import {
  addAnchor,
  describeError,
  getTracksAt,
  removeAnchor,
  sourceUrl,
  type Box,
  type FrameTracks,
  type Track,
  type VideoMeta,
} from "@/lib/api";
import { formatClock } from "@/lib/format";
import { gapsToFill, nextGapMoment } from "@/lib/trackMath";
import { AnchorList } from "@/components/AnchorList";
import { DebugVideoPanel } from "@/components/DebugVideoPanel";
import { FindPlaysButton } from "@/components/FindPlaysButton";
import { FixPanel, type FixState } from "@/components/FixPanel";
import { PeopleButtons } from "@/components/FrameWithBoxes";
import { TrackOverlayPlayer } from "@/components/TrackOverlayPlayer";
import { TrackSummary, TrackTimeline, timelineLength } from "@/components/TrackTimeline";

/** FrameTracks stores boxes as [x1, y1, x2, y2]; PeopleButtons wants named corners. */
function toBoxes(frame: FrameTracks): Box[] {
  return frame.people.map((p) => ({ id: p.id, x1: p.box[0], y1: p.box[1], x2: p.box[2], y2: p.box[3], conf: p.conf }));
}

type TrackResultsProps = {
  videoId: string;
  video: VideoMeta;
  track: Track;
  onTrackChange: (track: Track) => void;
};

/** The finished track: video with your box, the timeline, fixes, and the debug video. */
export function TrackResults({ videoId, video, track, onTrackChange }: TrackResultsProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [fix, setFix] = useState<FixState>({ kind: "off" });
  // Walking through the gaps: null when we aren't, otherwise how many we skipped in a row.
  const [skips, setSkips] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [removingT, setRemovingT] = useState<number | null>(null);
  // Counts track changes. Every fix deletes the old debug video on the server, so the debug
  // panel is re-created (key={trackVersion}) and asks the server again instead of showing it.
  const [trackVersion, setTrackVersion] = useState(0);
  // Numbers each "who's here?" request, so a slow old answer can't show up after Cancel.
  const fixRequest = useRef(0);

  const total = timelineLength(track, video.duration);
  const sampleSeconds = 1 / track.sample_fps;
  const filling = skips !== null;

  function applyTrack(next: Track) {
    onTrackChange(next);
    setTrackVersion((v) => v + 1);
  }

  /** The person boxes belong to one moment. If the video moves away from it, they'd be wrong. */
  function leaveFixIfMoved(t: number) {
    const fixT = fix.kind === "loading" ? fix.t : fix.kind === "picking" ? fix.frame.t : null;
    if (fixT !== null && Math.abs(t - fixT) > sampleSeconds) cancelFix();
  }

  function handleTimeChange(t: number) {
    setCurrentTime(t);
    leaveFixIfMoved(t); // e.g. dragging the video's own scrubber while picking
  }

  function seek(t: number) {
    const player = videoRef.current;
    if (!player) return;
    const clamped = Math.min(Math.max(t, 0), total);
    player.currentTime = clamped;
    setCurrentTime(clamped); // move the playhead now, without waiting for the video to catch up
    leaveFixIfMoved(clamped);
  }

  function startFix() {
    if (videoRef.current) showPeopleAt(videoRef.current.currentTime);
  }

  /** Stop the video at t and draw a box around everyone, so you can tap yourself. */
  async function showPeopleAt(t: number) {
    const player = videoRef.current;
    if (!player) return;
    player.pause();
    player.scrollIntoView({ block: "nearest" });
    player.currentTime = t; // move first: a late time update from the old moment would cancel this fix
    setCurrentTime(t);
    const ticket = ++fixRequest.current;
    setFix({ kind: "loading", t });
    setError(null);
    setNotice(null);
    try {
      const frame = await getTracksAt(videoId, t);
      if (ticket !== fixRequest.current) return;
      // Jump to the exact sampled frame the boxes came from, so they line up with the picture.
      player.currentTime = frame.t;
      setCurrentTime(frame.t);
      setFix({ kind: "picking", frame });
    } catch (err) {
      if (ticket !== fixRequest.current) return;
      cancelFix();
      setError(describeError(err));
    }
  }

  function cancelFix() {
    fixRequest.current++;
    setFix({ kind: "off" });
    setSkips(null);
  }

  /** Show the next moment where you're lost. `after` is where we are now, `skipped` how often you just skipped. */
  function goToNextGap(gaps: [number, number][], after: number, skipped: number) {
    const t = nextGapMoment(gaps, after, skipped, sampleSeconds);
    if (t === null) {
      cancelFix();
      setNotice("That was the last gap before the end of the game.");
      return;
    }
    setSkips(skipped);
    showPeopleAt(t);
  }

  function fillGaps() {
    const gaps = track.summary.lost_segments;
    const here = videoRef.current?.currentTime ?? 0;
    const anyAhead = nextGapMoment(gaps, here, 0, sampleSeconds) !== null;
    goToNextGap(gaps, anyAhead ? here : 0, 0);
  }

  function skipMoment() {
    if (fix.kind !== "picking") return;
    goToNextGap(track.summary.lost_segments, fix.frame.t, (skips ?? 0) + 1);
  }

  async function pickPerson(personId: number) {
    if (fix.kind !== "picking") return;
    const { frame } = fix;
    setFix({ kind: "saving", frame, personId });
    setError(null);
    try {
      const fixed = await addAnchor(videoId, frame.t, personId);
      applyTrack(fixed);
      if (filling) {
        goToNextGap(fixed.summary.lost_segments, frame.t, 0);
        return;
      }
      setFix({ kind: "off" });
      setNotice(`Saved. The track now follows the player you tapped at ${formatClock(frame.t)}.`);
    } catch (err) {
      setFix({ kind: "picking", frame }); // let them try again
      setError(describeError(err));
    }
  }

  async function deleteAnchor(t: number) {
    setRemovingT(t);
    setError(null);
    setNotice(null);
    try {
      applyTrack(await removeAnchor(videoId, t));
      setNotice(`Removed your fix at ${formatClock(t)}.`);
    } catch (err) {
      setError(describeError(err));
    } finally {
      setRemovingT(null);
    }
  }

  const fixFrame = fix.kind === "picking" || fix.kind === "saving" ? fix.frame : null;
  const overlay = fixFrame ? (
    <PeopleButtons
      boxes={toBoxes(fixFrame)}
      width={fixFrame.width}
      height={fixFrame.height}
      selectedId={fix.kind === "saving" ? fix.personId : null}
      onSelect={pickPerson}
      disabled={fix.kind === "saving"}
    />
  ) : null;

  return (
    <div className="flex flex-col gap-6">
      <TrackSummary track={track} onSeek={seek} />

      <section aria-label="Your game film with tracking" className="flex flex-col gap-3">
        <TrackOverlayPlayer
          src={sourceUrl(videoId)}
          track={track}
          videoRef={videoRef}
          hideBox={fix.kind !== "off"}
          overlay={overlay}
          onTimeChange={handleTimeChange}
          // Pressing play makes the boxes stale, so leave fix mode.
          onPlay={() => {
            if (fix.kind === "loading" || fix.kind === "picking") cancelFix();
          }}
        />
        <TrackTimeline track={track} duration={video.duration} currentTime={currentTime} onSeek={seek} />
      </section>

      <FixPanel
        fix={fix}
        gapsLeft={gapsToFill(track.summary.lost_segments, sampleSeconds).length}
        filling={filling}
        onStart={startFix}
        onFillGaps={fillGaps}
        onSkip={skipMoment}
        onCancel={cancelFix}
      />

      {error && (
        <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800">
          {error}
        </p>
      )}
      {notice && (
        <p role="status" className="rounded-lg bg-emerald-50 px-3 py-2 text-sm text-emerald-900">
          {notice}
        </p>
      )}

      <AnchorList
        videoId={videoId}
        anchors={track.anchors}
        removingT={removingT}
        onJump={seek}
        onRemove={deleteAnchor}
      />

      <DebugVideoPanel key={trackVersion} videoId={videoId} />

      <FindPlaysButton videoId={videoId} />
    </div>
  );
}
