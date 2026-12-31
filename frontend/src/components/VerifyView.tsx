"use client";

import { useEffect, useId, useRef, useState } from "react";
import { describeError, isNotFound, isValidReelId } from "@/lib/api";
import { formatClockTenths, formatMadeAt } from "@/lib/format";
import { playerTagline } from "@/lib/playerInfo";
import { usePauseWhenHidden } from "@/lib/usePauseWhenHidden";
import { apiFileUrl, getVerifyInfo, type VerifyInfo } from "@/lib/verifyApi";
import { VerifyBlurNote } from "@/components/BlurNotes";
import { ClipCompare } from "@/components/ClipCompare";
import { SignedPlayer } from "@/components/SignedPlayer";
import {
  CheckCopyCard,
  HowVerifyWorks,
  SignatureBanner,
  SourceFingerprint,
  VerifyNotFound,
  VerifySkeleton,
} from "@/components/VerifyParts";
import { secondaryButton } from "@/components/buttonStyles";

type LoadError = { notFound: boolean; message: string };

/** The public verify page for one reel: signature, athlete, the reel, and every clip next to its source. */
export default function VerifyView({ reelId }: { reelId: string }) {
  // Check the id's shape before asking the server, so a mistyped link gets a clear answer.
  const validId = isValidReelId(reelId);
  const [info, setInfo] = useState<VerifyInfo | null>(null);
  const [loadError, setLoadError] = useState<LoadError | null>(null);
  const [attempt, setAttempt] = useState(0); // "Try again" bumps this to ask the server again

  useEffect(() => {
    if (!validId) return;
    let cancelled = false;
    getVerifyInfo(reelId).then(
      (found) => {
        if (cancelled) return;
        setInfo(found);
        setLoadError(null); // the page may be back from being hidden, with an old error on it
      },
      (err) => {
        if (!cancelled) setLoadError({ notFound: isNotFound(err), message: describeError(err) });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [reelId, validId, attempt]);

  function retry() {
    setLoadError(null);
    setAttempt((n) => n + 1);
  }

  if (!validId || loadError?.notFound) return <VerifyNotFound />;

  if (loadError) {
    return (
      <section role="alert" className="flex flex-col items-start gap-3 rounded-2xl border border-red-200 bg-red-50 p-6 text-red-900">
        <h2 className="text-xl font-bold tracking-tight">We couldn&apos;t load this reel&apos;s record</h2>
        <p>{loadError.message}</p>
        <button type="button" className={secondaryButton} onClick={retry}>
          Try again
        </button>
      </section>
    );
  }

  if (!info) return <VerifySkeleton />;
  return <VerifyDetails info={info} />;
}

function VerifyDetails({ info }: { info: VerifyInfo }) {
  const { manifest } = info;
  const videoRef = useRef<HTMLVideoElement>(null);
  usePauseWhenHidden(videoRef);
  const athleteId = useId();
  const clipsId = useId();
  const tagline = playerTagline(manifest.player);
  const reelUrl = apiFileUrl(info.reel_video_url);
  const clips = [...info.clips].sort((a, b) => a.reel_start - b.reel_start);
  const { width, height } = manifest.reel;

  return (
    <div className="flex flex-col gap-6">
      <SignatureBanner valid={info.signature_valid} keyFingerprint={info.key_fingerprint} />

      <section aria-labelledby={athleteId} className="flex flex-col gap-3">
        <div>
          <p className="text-sm font-semibold text-slate-500">Highlight reel of</p>
          <h2 id={athleteId} className="text-2xl font-bold tracking-tight break-words text-slate-900">
            {manifest.player.name}
          </h2>
          {!info.signature_valid && tagline && <p className="text-slate-600">{tagline}</p>}
        </div>
        {info.signature_valid && <SignedPlayer player={manifest.player} />}
        <video
          ref={videoRef}
          src={reelUrl}
          controls
          playsInline // phones play it inside the page instead of jumping to full screen
          preload="metadata"
          className="block max-h-[70vh] w-full rounded-xl bg-black shadow-sm"
          style={{ aspectRatio: `${width} / ${height}` }}
          aria-label={`${manifest.player.name}'s full highlight reel`}
        >
          Your browser can&apos;t play this video.
        </video>
        {info.blur_others && <VerifyBlurNote />}
      </section>

      <dl className="flex flex-col gap-4 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <SourceFingerprint sha256={manifest.source.sha256} />
        <div className="grid gap-4 sm:grid-cols-2">
          <div className="flex flex-col gap-1">
            <dt className="text-sm font-semibold text-slate-700">Reel made</dt>
            <dd className="text-slate-900">{formatMadeAt(manifest.created_at)}</dd>
          </div>
          <div className="flex flex-col gap-1">
            <dt className="text-sm font-semibold text-slate-700">Length</dt>
            <dd className="text-slate-900">
              {formatClockTenths(manifest.reel.duration)} reel · {clips.length} {clips.length === 1 ? "clip" : "clips"}{" "}
              from a {formatClockTenths(manifest.source.duration)} game film
            </dd>
          </div>
        </div>
      </dl>

      <section aria-labelledby={clipsId} className="flex flex-col gap-3">
        <div>
          <h2 id={clipsId} className="text-xl font-bold tracking-tight text-slate-900">
            Every clip next to the full game film
          </h2>
          <p className="text-slate-600">
            Each card shows a clip as it appears in the reel, next to the same moment{" "}
            {info.blur_others ? "of the game film, blurred the same way" : "cut straight from the original game film"}. They
            should show exactly the same play. &ldquo;Play both&rdquo; starts them together from the clip&apos;s first
            frame, with the reel&apos;s sound. Only the reel has the &ldquo;Verified by ClipIt&rdquo; badge: the original
            film never had one.
          </p>
        </div>
        <ol className="flex flex-col gap-4">
          {clips.map((clip) => (
            <li key={clip.index}>
              <ClipCompare
                clip={clip}
                number={clip.index + 1} // same numbering as the "Check a reel" results
                reelUrl={reelUrl}
                width={width}
                height={height}
                signed={info.signature_valid}
                blurred={info.blur_others}
              />
            </li>
          ))}
        </ol>
      </section>

      <CheckCopyCard reelId={info.reel_id} />
      <HowVerifyWorks reelId={info.reel_id} />
    </div>
  );
}
