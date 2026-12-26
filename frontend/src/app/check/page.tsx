import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import CheckForm, { CheckFormSkeleton } from "@/components/CheckForm";

export const metadata: Metadata = {
  title: "Check a reel — ClipIt Verified",
};

export default function CheckPage({ searchParams }: PageProps<"/check">) {
  return (
    <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-8 px-5 py-10 sm:py-14">
      <header className="flex flex-col gap-3">
        <Link
          href="/"
          className="w-fit rounded text-sm font-semibold tracking-wide text-emerald-700 uppercase hover:text-emerald-800 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
        >
          ClipIt Verified
        </Link>
        <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">Check a highlight reel</h1>
        <p className="max-w-2xl text-slate-600">
          Got a highlight video from a player? Upload it here. ClipIt compares its frames with the reel&apos;s signed
          record of the full game film, so you can see whether a clip was cut, swapped or added, even if the video was
          re-compressed or resized since. It can miss small changes inside the picture, like one player or the ball.
        </p>
      </header>

      {/* The form starts from ?reel= in the address, which isn't known at build time, so this part
          streams in after a skeleton instead of being prerendered. */}
      <Suspense fallback={<CheckFormSkeleton />}>
        <CheckFormForThisPage searchParams={searchParams} />
      </Suspense>
    </main>
  );
}

// Read ?reel= from THIS page's own URL and hand it down (Next keeps the last few pages alive but
// hidden, so a hook reading "the URL on screen" could see another page's). ?reel= comes from a reel's
// "Check a copy of this reel" link. key={reel}: Next reuses this page for /check?reel=<another>, and a
// new key gives that reel a fresh, empty form instead of the last reel's text and result.
async function CheckFormForThisPage({ searchParams }: Pick<PageProps<"/check">, "searchParams">) {
  const { reel } = await searchParams;
  const text = typeof reel === "string" ? reel : "";
  return <CheckForm key={text} initialReel={text} />;
}
