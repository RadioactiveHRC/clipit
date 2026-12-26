import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import VerifyView from "@/components/VerifyView";
import { VerifySkeleton } from "@/components/VerifyParts";

export const metadata: Metadata = {
  title: "Verify a highlight reel — ClipIt Verified",
  // Verify links are unlisted: only people the player shares a link with should find a reel.
  robots: { index: false, follow: false },
};

export default function VerifyPage({ params }: PageProps<"/v/[reelId]">) {
  return (
    <main className="mx-auto flex w-full max-w-5xl flex-1 flex-col gap-6 px-5 py-10 sm:py-14">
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
        <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">Where does this reel come from?</h1>
        <p className="max-w-2xl text-slate-600">
          ClipIt keeps a signed record of where in the full game film each clip was cut from. Below you can see if
          that record is intact, and watch every clip next to the same moment of the game film.
        </p>
      </header>

      {/* The reel id comes from the URL, which isn't known at build time, so this part
          streams in after a skeleton instead of being prerendered. */}
      <Suspense fallback={<VerifySkeleton />}>
        <VerifyViewForThisPage params={params} />
      </Suspense>
    </main>
  );
}

// Read the id from THIS page's own URL and hand it down. Why not useParams() in the component?
// Next keeps the last few pages alive but hidden, so you can come back to them instantly, and
// useParams() always describes the page on screen. A hidden page would see the wrong id.
async function VerifyViewForThisPage({ params }: { params: Promise<{ reelId: string }> }) {
  const { reelId } = await params;
  return <VerifyView reelId={reelId} />;
}
