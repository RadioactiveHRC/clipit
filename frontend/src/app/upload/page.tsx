import type { Metadata } from "next";
import Link from "next/link";
import UploadForm from "@/components/UploadForm";

export const metadata: Metadata = {
  title: "Upload game film — ClipIt Verified",
};

export default function UploadPage() {
  return (
    <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col gap-8 px-5 py-12 sm:py-16">
      <header className="flex flex-col gap-3">
        <Link
          href="/"
          className="w-fit rounded text-sm font-semibold tracking-wide text-emerald-700 uppercase hover:text-emerald-800 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
        >
          ClipIt Verified
        </Link>
        <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">Upload your game film</h1>
        <p className="max-w-xl text-slate-600">
          Upload the full game, not a highlight reel. ClipIt fingerprints the original file so every clip it cuts
          can be traced back to it. Next, you&apos;ll click on yourself so we know who to follow.
        </p>
      </header>
      <UploadForm />
    </main>
  );
}
