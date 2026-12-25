import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import TrackView, { TrackSkeleton } from "@/components/TrackView";

export const metadata: Metadata = {
  title: "Follow your player — ClipIt Verified",
};

export default function TrackPage({ params }: PageProps<"/videos/[id]/track">) {
  return (
    <main className="mx-auto flex w-full max-w-5xl flex-1 flex-col gap-6 px-5 py-10 sm:py-14">
      <header className="flex flex-col gap-3">
        <Link
          href="/"
          className="w-fit rounded text-sm font-semibold tracking-wide text-emerald-700 uppercase hover:text-emerald-800 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
        >
          ClipIt Verified
        </Link>
        <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">Check your track</h1>
        <p className="max-w-2xl text-slate-600">
          Play the film and watch the green box. If it ever jumps to someone else, stop there and fix it with one tap.
          Where the timeline is red, ClipIt lost you and needs a tap to pick you up again.
        </p>
      </header>

      {/* The video id comes from the URL, which isn't known at build time, so this part
          streams in after a skeleton instead of being prerendered. */}
      <Suspense fallback={<TrackSkeleton />}>
        <TrackViewForThisPage params={params} />
      </Suspense>
    </main>
  );
}

// Read the id from THIS page's own URL and hand it down. Why not useParams() in the component?
// Next keeps the last few pages alive but hidden, so you can come back to them instantly, and
// useParams() always describes the page on screen. A hidden page would see the wrong id.
async function TrackViewForThisPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return <TrackView videoId={id} />;
}
