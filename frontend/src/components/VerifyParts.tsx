"use client";

import Link from "next/link";
import { useId, useState } from "react";
import { manifestDownloadUrl, publicKeyUrl } from "@/lib/verifyApi";
import { primaryButton, secondaryButton } from "@/components/buttonStyles";

// Small pieces of the public verify page (/v/<reel id>), kept here so VerifyView stays short.

/** The big line at the top: is the signed record intact? */
export function SignatureBanner({ valid, keyFingerprint }: { valid: boolean; keyFingerprint: string }) {
  // useId, not a fixed id: Next keeps recently visited pages hidden in the document, and two verify
  // pages must not share ids.
  const headingId = useId();
  if (valid) {
    return (
      <section aria-labelledby={headingId} className="flex flex-col gap-1 rounded-2xl border border-emerald-300 bg-emerald-50 p-5">
        <h2 id={headingId} className="text-2xl font-bold tracking-tight text-emerald-950">
          <span aria-hidden="true" className="mr-2">✅</span>Signed by ClipIt
        </h2>
        <p className="text-emerald-950">
          ClipIt signed this reel&apos;s record when it cut the clips, and nobody has changed it since.
        </p>
        <p className="text-sm text-emerald-900/80">
          Key fingerprint <code className="rounded bg-white/70 px-1.5 py-0.5 font-mono break-all">{keyFingerprint}</code>
        </p>
      </section>
    );
  }
  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-1 rounded-2xl border border-red-300 bg-red-50 p-5">
      <h2 id={headingId} className="text-2xl font-bold tracking-tight text-red-900">
        <span aria-hidden="true" className="mr-2">❌</span>Signature doesn&apos;t match
      </h2>
      <p className="text-red-900">
        This isn&apos;t the record ClipIt signed for this reel: something in it was changed. Don&apos;t trust the
        player details or clip times below.
      </p>
    </section>
  );
}

/** The SHA-256 of the full game file: short by default, with a button to show all 64 characters. */
export function SourceFingerprint({ sha256 }: { sha256: string }) {
  const [showFull, setShowFull] = useState(false);
  const fullId = useId();
  return (
    <div className="flex flex-col gap-1">
      <dt className="text-sm font-semibold text-slate-700">Full game film fingerprint (SHA-256)</dt>
      <dd className="flex flex-col gap-1.5">
        <div className="flex flex-wrap items-center gap-2">
          <code id={fullId} className="min-w-0 rounded bg-slate-100 px-2 py-1 font-mono text-sm break-all text-slate-900">
            {showFull ? sha256 : `${sha256.slice(0, 16)}…`}
          </code>
          <button
            type="button"
            aria-expanded={showFull}
            aria-controls={fullId}
            onClick={() => setShowFull((open) => !open)}
            className="rounded-md px-2 py-1 text-sm font-semibold text-emerald-800 underline-offset-2 hover:underline focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
          >
            {showFull ? "Show less" : "Show full"}
          </button>
        </div>
        <p className="text-sm text-slate-600">
          A code computed from every byte of the original game file: change even one frame of that file and this code
          comes out completely different.
        </p>
      </dd>
    </div>
  );
}

/** The link to the upload checker, with this reel already filled in. */
export function CheckCopyCard({ reelId }: { reelId: string }) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} className="flex flex-col items-start gap-2 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <h2 id={headingId} className="font-semibold text-slate-900">
        Got a copy of this reel?
      </h2>
      <p className="text-sm text-slate-600">
        Upload the video you were sent. ClipIt compares its frames with this signed record, so you&apos;ll see if a
        clip was cut, swapped or replaced, even after the video was re-compressed or resized.
      </p>
      <Link href={`/check?reel=${encodeURIComponent(reelId)}`} className={primaryButton}>
        Check a copy of this reel
      </Link>
    </section>
  );
}

/** A plain-English explanation, plus the two links anyone can use to check the signature themselves. */
export function HowVerifyWorks({ reelId }: { reelId: string }) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <h2 id={headingId} className="font-semibold text-slate-900">
        How this works
      </h2>
      <ol className="flex list-decimal flex-col gap-2 pl-5 text-sm text-slate-700">
        <li>
          When the reel was made, ClipIt fingerprinted the whole game file (SHA-256), took a picture fingerprint of
          every frame of each clip, cut straight from the original film, and fingerprinted the title card with the
          player&apos;s name.
        </li>
        <li>
          It wrote those fingerprints, the clip times and the player&apos;s details into a record and signed it with
          ClipIt&apos;s private key (Ed25519). Changing even one letter of the record breaks the signature.
        </li>
        <li>
          Anyone can check the signature with ClipIt&apos;s public key, and anyone can upload a copy of the reel to
          compare its frames with the record.
        </li>
      </ol>
      <div className="flex flex-wrap gap-2">
        <a href={manifestDownloadUrl(reelId)} className={secondaryButton}>
          Download the signed record (JSON)
        </a>
        <a href={publicKeyUrl()} target="_blank" rel="noopener noreferrer" className={secondaryButton}>
          ClipIt&apos;s public key<span className="sr-only"> (opens in a new tab)</span>
        </a>
      </div>
    </section>
  );
}

/** Shown for a mistyped or unknown /v/ link. */
export function VerifyNotFound() {
  return (
    <section role="alert" className="flex flex-col items-start gap-3 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
      <h2 className="text-xl font-bold tracking-tight text-slate-900">This verify link doesn&apos;t exist</h2>
      <p className="text-slate-600">
        Check that the link was copied exactly. It ends in <code className="font-mono">/v/</code> and 10 letters and
        numbers. If you have the video itself, you can still check it.
      </p>
      <Link href="/check" className={primaryButton}>
        Check a reel
      </Link>
    </section>
  );
}

/** Grey placeholders shaped like the page, shown while it loads. */
export function VerifySkeleton() {
  return (
    <div role="status" className="flex flex-col gap-4">
      <div className="h-24 w-full animate-pulse rounded-2xl bg-slate-200" />
      <div className="aspect-video w-full animate-pulse rounded-xl bg-slate-200" />
      <p className="text-sm text-slate-600">Loading the signed record…</p>
    </div>
  );
}
