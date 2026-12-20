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
import { AnchorList } from "@/components/AnchorList";
import { DebugVideoPanel } from "@/components/DebugVideoPanel";
import { PeopleButtons } from "@/components/FrameWithBoxes";
import { TrackOverlayPlayer } from "@/components/TrackOverlayPlayer";
import { TrackSummary, TrackTimeline, timelineLength } from "@/components/TrackTimeline";
import { primaryButton, secondaryButton } from "@/components/buttonStyles";

// "Fix the track here" goes through these steps. One value, so we never show two at once.
type FixState =
  | { kind: "off" }
  | { kind: "loading"; t: number } // asking the server who was on screen
  | { kind: "picking"; frame: FrameTracks } // boxes are shown, waiting for a tap
  | { kind: "saving"; frame: FrameTracks; personId: number }; // re-following with the new anchor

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
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [removingT, setRemovingT] = useState<number | null>(null);
  // Counts track changes. Every fix deletes the old debug video on the server, so the debug
  // panel is re-created (key={trackVersion}) and asks the server again instead of showing it.
  const [trackVersion, setTrackVersion] = useState(0);
  // Numbers each "who's here?" request, so a slow old answer can't show up after Cancel.
  const fixRequest = useRef(0);

  const total = timelineLength(track, video.duration);

  function applyTrack(next: Track) {
    onTrackChange(next);
    setTrackVersion((v) => v + 1);
  }

  /** The person boxes belong to one moment. If the video moves away from it, they'd be wrong. */
  function leaveFixIfMoved(t: number) {
    const fixT = fix.kind === "loading" ? fix.t : fix.kind === "picking" ? fix.frame.t : null;
    if (fixT !== null && Math.abs(t - fixT) > 1 / track.sample_fps) cancelFix();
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

  async function startFix() {
    const player = videoRef.current;
    if (!player) return;
    player.pause();
    const ticket = ++fixRequest.current;
    setFix({ kind: "loading", t: player.currentTime });
    setError(null);
    setNotice(null);
    try {
      const frame = await getTracksAt(videoId, player.currentTime);
      if (ticket !== fixRequest.current) return;
      // Jump to the exact sampled frame the boxes came from, so they line up with the picture.
      player.currentTime = frame.t;
      setCurrentTime(frame.t);
      setFix({ kind: "picking", frame });
    } catch (err) {
      if (ticket !== fixRequest.current) return;
      setFix({ kind: "off" });
      setError(describeError(err));
    }
  }

  function cancelFix() {
    fixRequest.current++;
    setFix({ kind: "off" });
  }

  async function pickPerson(personId: number) {
    if (fix.kind !== "picking") return;
    const { frame } = fix;
    setFix({ kind: "saving", frame, personId });
    setError(null);
    try {
      applyTrack(await addAnchor(videoId, frame.t, personId));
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

      <FixPanel fix={fix} onStart={startFix} onCancel={cancelFix} />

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

      <section className="flex flex-col items-start gap-2 rounded-xl border border-dashed border-slate-300 p-4">
        <button type="button" className={primaryButton} disabled aria-describedby="next-step-note">
          Next: find plays (coming soon)
        </button>
        <p id="next-step-note" className="text-sm text-slate-600">
          Next, ClipIt will use this track to spot your plays and cut them into clips.
        </p>
      </section>
    </div>
  );
}

type FixPanelProps = { fix: FixState; onStart: () => void; onCancel: () => void };

/** The "Fix the track here" button, and the instructions while you pick yourself. */
function FixPanel({ fix, onStart, onCancel }: FixPanelProps) {
  if (fix.kind === "off") {
    return (
      <div className="flex flex-col gap-2 rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:flex-row sm:items-center sm:justify-between">
        <p className="text-sm text-slate-700">
          Box on the wrong player, or missing? Stop the video where you&apos;re clearly visible, then fix it.
        </p>
        <button type="button" className={`${primaryButton} shrink-0`} onClick={onStart}>
          Fix the track here
        </button>
      </div>
    );
  }

  let message: string;
  if (fix.kind === "loading") message = `Finding everyone at ${formatClock(fix.t)}…`;
  else if (fix.kind === "saving") message = "Saving and re-following you…";
  else if (fix.frame.people.length === 0)
    message = `Nobody was detected at ${formatClock(fix.frame.t)}. Cancel and try a moment nearby.`;
  else {
    const count = fix.frame.people.length;
    message = `We found ${count} ${count === 1 ? "person" : "people"} at ${formatClock(fix.frame.t)}. Tap the box around you.`;
  }

  return (
    <div
      aria-live="polite"
      className="flex flex-col gap-2 rounded-xl border border-amber-300 bg-amber-50 p-4 sm:flex-row sm:items-center sm:justify-between"
    >
      <p className="text-sm font-medium text-amber-950">{message}</p>
      <button type="button" className={`${secondaryButton} shrink-0`} onClick={onCancel} disabled={fix.kind === "saving"}>
        Cancel
      </button>
    </div>
  );
}
