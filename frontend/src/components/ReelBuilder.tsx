"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { createReel, describeError, getPlayer, isConflict, listReels, type Play } from "@/lib/api";
import { formatClockTenths, formatLength } from "@/lib/format";
import { rememberReel } from "@/lib/myReels";
import { checkPlayer, EMPTY_FORM, toForm, type PlayerErrors, type PlayerForm } from "@/lib/playerInfo";
import { playLength, reelBlocker, TITLE_CARD_SECONDS, totalClipSeconds } from "@/lib/playsMath";
import { useStarting } from "@/lib/useStarting";
import { fieldId, PlayerFields } from "@/components/PlayerFields";
import { primaryButton } from "@/components/buttonStyles";

const FIELD_ORDER: (keyof PlayerForm)[] = ["name", "number", "position", "grad_year"];

const smallButton =
  "rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-semibold text-slate-800 hover:bg-slate-50 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none aria-disabled:cursor-not-allowed aria-disabled:opacity-40";

type ReelBuilderProps = {
  videoId: string;
  plays: Play[]; // the kept plays, in reel order
  playsFoundAt: string; // Plays.created_at: which "find plays" run these plays came from
  onMove: (index: number, direction: -1 | 1) => void;
  onPreview: (play: Play) => void;
};

/** "Your reel": the kept plays in order, the title card details, and the "Make my reel" button. */
export function ReelBuilder({ videoId, plays, playsFoundAt, onMove, onPreview }: ReelBuilderProps) {
  const router = useRouter();
  const idPrefix = `player-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const reasonId = `${idPrefix}-reason`;
  const blurHintId = `${idPrefix}-blur-hint`;
  const [form, setForm] = useState<PlayerForm>(EMPTY_FORM);
  const [errors, setErrors] = useState<PlayerErrors>({});
  const [blurOthers, setBlurOthers] = useState(true); // on unless you say no: the others never chose to be online
  const [submitting, setSubmitting] = useStarting();
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [busyReelId, setBusyReelId] = useState<string | null>(null); // the reel already being made, after a 409
  const [moveNotice, setMoveNotice] = useState("");
  // Set once you type, so the saved details arriving late never overwrite what you typed.
  const edited = useRef(false);

  const blocker = reelBlocker(plays);
  const clipSeconds = totalClipSeconds(plays);

  // Fill the form with the details saved last time (404 just means none saved yet: start empty).
  useEffect(() => {
    let cancelled = false;
    getPlayer(videoId).then(
      (player) => {
        if (!cancelled && !edited.current) setForm(toForm(player));
      },
      () => {}, // nothing saved yet, or the server is busy: an empty form is fine
    );
    return () => {
      cancelled = true;
    };
  }, [videoId]);

  function change(field: keyof PlayerForm, value: string) {
    edited.current = true;
    setForm((current) => ({ ...current, [field]: value }));
    setErrors((current) => ({ ...current, [field]: undefined })); // the old problem may be fixed now
  }

  function move(index: number, direction: -1 | 1) {
    const target = index + direction;
    if (target < 0 || target >= plays.length) return;
    const play = plays[index];
    onMove(index, direction);
    setMoveNotice(`Moved ${formatClockTenths(play.start)} to ${formatClockTenths(play.end)} to spot ${target + 1} of ${plays.length}.`);
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submitting || blocker) return;
    const { player, errors: problems } = checkPlayer(form);
    setErrors(problems);
    const firstProblem = FIELD_ORDER.find((field) => problems[field]);
    if (firstProblem) {
      document.getElementById(fieldId(idPrefix, firstProblem))?.focus();
      return;
    }

    setSubmitting(true);
    setSubmitError(null);
    setBusyReelId(null);
    try {
      const reel = await createReel(videoId, {
        player,
        play_ids: plays.map((play) => play.id),
        plays_created_at: playsFoundAt,
        blur_others: blurOthers,
      });
      rememberReel(reel); // gives the reel page your unblurred reel and its "Back to your plays" link
      router.push(`/reels/${encodeURIComponent(reel.reel_id)}`); // keep "Starting…" until it opens
    } catch (err) {
      setSubmitting(false);
      if (!isConflict(err)) {
        setSubmitError(describeError(err));
        return;
      }
      // Only one reel per video is made at a time. Find it, so we can link to its progress.
      setSubmitError("A reel for this video is already being made. Wait for it to finish, then make another one.");
      try {
        const busy = (await listReels(videoId)).find((reel) => reel.status === "rendering");
        if (busy) rememberReel(busy);
        setBusyReelId(busy?.reel_id ?? null);
      } catch {
        // The link is a bonus; the message above already explains what happened.
      }
    }
  }

  return (
    <section aria-labelledby="reel-heading" className="flex flex-col gap-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <div>
        <h2 id="reel-heading" className="text-xl font-bold tracking-tight text-slate-900">
          Your reel
        </h2>
        <p className="text-sm text-slate-600">
          Every play you keep goes in, in this order, after a title card. Each clip gets a small &ldquo;Verified by
          ClipIt&rdquo; badge with a link back to the full game film.
        </p>
      </div>

      {plays.length === 0 ? (
        <p className="rounded-lg border border-dashed border-slate-300 p-4 text-sm text-slate-600">
          No plays kept yet. Press <strong>Keep</strong> on the plays you want in your reel.
        </p>
      ) : (
        <div className="flex flex-col gap-2">
          <ol aria-label="Clips in your reel, in order" className="flex flex-col divide-y divide-slate-100 rounded-lg border border-slate-200">
            {plays.map((play, index) => {
              const range = `${formatClockTenths(play.start)} to ${formatClockTenths(play.end)}`;
              return (
                <li key={play.id} className="flex flex-wrap items-center gap-x-3 gap-y-2 px-3 py-2">
                  <span aria-hidden="true" className="w-5 font-mono text-sm font-bold text-slate-400">
                    {index + 1}
                  </span>
                  <span className="min-w-[10rem] flex-1 text-sm text-slate-800">
                    <span className="font-mono font-semibold whitespace-nowrap">
                      {formatClockTenths(play.start)}–{formatClockTenths(play.end)}
                    </span>{" "}
                    <span className="text-slate-500">
                      · {formatLength(playLength(play))} · play #{play.rank}
                    </span>
                  </span>
                  <span className="ml-8 flex gap-1.5 sm:ml-0">
                    <button type="button" className={smallButton} onClick={() => onPreview(play)} aria-label={`Preview clip ${index + 1}, ${range}`}>
                      Preview
                    </button>
                    {/* aria-disabled (not disabled) keeps keyboard focus on the button after it moves to the top or bottom. */}
                    <button
                      type="button"
                      className={smallButton}
                      aria-disabled={index === 0}
                      aria-label={`Move clip ${index + 1}, ${range}, up`}
                      onClick={() => move(index, -1)}
                    >
                      Up
                    </button>
                    <button
                      type="button"
                      className={smallButton}
                      aria-disabled={index === plays.length - 1}
                      aria-label={`Move clip ${index + 1}, ${range}, down`}
                      onClick={() => move(index, 1)}
                    >
                      Down
                    </button>
                  </span>
                </li>
              );
            })}
          </ol>
          <p className="text-sm text-slate-700">
            {plays.length} {plays.length === 1 ? "clip" : "clips"}: {formatClockTenths(clipSeconds)} of plays +{" "}
            {TITLE_CARD_SECONDS} s title card ={" "}
            <strong>{formatClockTenths(clipSeconds + TITLE_CARD_SECONDS)} reel</strong>
          </p>
        </div>
      )}
      <p role="status" className="sr-only">
        {moveNotice}
      </p>

      <form noValidate onSubmit={submit} className="flex flex-col gap-4">
        <PlayerFields idPrefix={idPrefix} form={form} errors={errors} disabled={submitting} onChange={change} />
        <div className="flex items-start gap-3">
          <input
            type="checkbox"
            id={`${idPrefix}-blur`}
            checked={blurOthers}
            disabled={submitting}
            onChange={(event) => setBlurOthers(event.target.checked)}
            aria-describedby={blurHintId}
            className="mt-0.5 h-5 w-5 shrink-0 accent-emerald-600 focus-visible:ring-4 focus-visible:ring-emerald-300 focus-visible:outline-none"
          />
          <div className="flex flex-col gap-1">
            <label htmlFor={`${idPrefix}-blur`} className="text-sm font-medium text-slate-800">
              On the public verify page, blur the other players
            </label>
            <p id={blurHintId} className="text-xs text-slate-500">
              Everything around you goes soft there, even the ball. People right next to you can stay sharp. The reel
              you download isn&apos;t blurred.
            </p>
          </div>
        </div>
        <div className="flex flex-col items-start gap-2">
          <button
            type="submit"
            className={`${primaryButton} px-6 py-3 text-base aria-disabled:cursor-not-allowed aria-disabled:opacity-50`}
            aria-disabled={Boolean(blocker) || submitting}
            aria-describedby={blocker ? reasonId : undefined}
          >
            {submitting ? "Starting…" : "Make my reel"}
          </button>
          {blocker && (
            <p id={reasonId} className="text-sm text-slate-600">
              {blocker}
            </p>
          )}
          {submitError && (
            <div role="alert" className="flex flex-col gap-1 rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-950">
              <p>{submitError}</p>
              {busyReelId && (
                <Link
                  href={`/reels/${encodeURIComponent(busyReelId)}`}
                  className="w-fit rounded font-semibold text-emerald-800 underline underline-offset-2 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
                >
                  Watch that reel&apos;s progress
                </Link>
              )}
            </div>
          )}
        </div>
      </form>
    </section>
  );
}
