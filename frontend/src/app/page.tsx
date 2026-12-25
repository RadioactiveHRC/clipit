import Link from "next/link";

export default function Home() {
  return (
    <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col justify-center gap-6 px-5 py-16">
      <p className="text-sm font-semibold tracking-wide text-emerald-700 uppercase">ClipIt Verified</p>
      <h1 className="text-4xl font-bold tracking-tight sm:text-5xl">Highlight reels a recruiter can actually trust.</h1>
      <p className="max-w-xl text-lg text-slate-600">
        ClipIt cuts a player&apos;s highlights from full game film and gives every clip a signed link back to the
        original footage. Coming together during Cosmo Hacks 2026.
      </p>
      <div className="flex flex-wrap items-center gap-3">
        <Link
          href="/upload"
          className="inline-flex items-center rounded-lg bg-emerald-600 px-5 py-3 font-semibold text-white shadow-sm hover:bg-emerald-700 focus-visible:ring-4 focus-visible:ring-emerald-300 focus-visible:outline-none"
        >
          Upload game film
        </Link>
        {/* For recruiters and coaches who were sent a reel and want to know if it's real. */}
        <Link
          href="/check"
          className="inline-flex items-center rounded-lg border border-slate-300 bg-white px-5 py-3 font-semibold text-slate-800 shadow-sm hover:bg-slate-50 focus-visible:ring-4 focus-visible:ring-emerald-300 focus-visible:outline-none"
        >
          Check a reel
        </Link>
      </div>
    </main>
  );
}
