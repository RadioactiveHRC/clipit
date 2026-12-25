import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import ReelView, { ReelSkeleton } from "@/components/ReelView";

export const metadata: Metadata = {
  title: "Your highlight reel — ClipIt Verified",
};

export default function ReelPage({ params, searchParams }: PageProps<"/reels/[reelId]">) {
  return (
    <main className="mx-auto flex w-full max-w-4xl flex-1 flex-col gap-6 px-5 py-10 sm:py-14">
      <header className="flex flex-col gap-3">
        <nav className="flex flex-wrap items-center justify-between gap-3">
          <Link
            href="/"
            className="w-fit rounded text-sm font-semibold tracking-wide text-emerald-700 uppercase hover:text-emerald-800 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
          >
            ClipIt Verified
          </Link>
          <Link
            href="/check"
            className="rounded text-sm font-semibold text-slate-700 hover:text-slate-900 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
          >
            Check a reel
          </Link>
        </nav>
        <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">Your highlight reel</h1>
      </header>

      {/* The reel id comes from the URL, which isn't known at build time, so this part
          streams in after a skeleton instead of being prerendered. */}
      <Suspense fallback={<ReelSkeleton />}>
        <ReelViewForThisPage params={params} searchParams={searchParams} />
      </Suspense>
    </main>
  );
}

// Game film ids are 12 lowercase hex characters. Anything else in ?video= is ignored.
const VIDEO_ID = /^[0-9a-f]{12}$/;

// Read the ids from THIS page's own URL and hand them down. Why not useParams() in the component?
// Next keeps the last few pages alive but hidden, so you can come back to them instantly, and
// useParams() always describes the page on screen. A hidden page would see the wrong id.
// ?video= is the game film the reel was cut from. Only the owner's own links (from the plays page)
// carry it, for "Back to your plays": the reel itself doesn't say, because that id opens the whole game.
async function ReelViewForThisPage({ params, searchParams }: PageProps<"/reels/[reelId]">) {
  const [{ reelId }, { video }] = await Promise.all([params, searchParams]);
  return <ReelView reelId={reelId} videoId={typeof video === "string" && VIDEO_ID.test(video) ? video : null} />;
}
