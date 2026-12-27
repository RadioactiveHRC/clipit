import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import ReelView, { ReelSkeleton } from "@/components/ReelView";

export const metadata: Metadata = {
  title: "Your highlight reel — ClipIt Verified",
  // Unlisted, like the verify page: anybody with the link can open it, but nobody should find it by searching.
  robots: { index: false, follow: false },
};

export default function ReelPage({ params }: PageProps<"/reels/[reelId]">) {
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
        <ReelViewForThisPage params={params} />
      </Suspense>
    </main>
  );
}

// Read the id from THIS page's own URL and hand it down. Why not useParams() in the component?
// Next keeps the last few pages alive but hidden, so you can come back to them instantly, and
// useParams() always describes the page on screen. A hidden page would see the wrong id.
async function ReelViewForThisPage({ params }: Pick<PageProps<"/reels/[reelId]">, "params">) {
  const { reelId } = await params;
  return <ReelView reelId={reelId} />;
}
