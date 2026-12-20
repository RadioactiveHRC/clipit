import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import PlayerPicker, { PickerSkeleton } from "@/components/PlayerPicker";

export const metadata: Metadata = {
  title: "Pick your player — ClipIt Verified",
};

export default function SelectPlayerPage() {
  return (
    <main className="mx-auto flex w-full max-w-5xl flex-1 flex-col gap-6 px-5 py-10 sm:py-14">
      <header className="flex flex-col gap-3">
        <Link
          href="/"
          className="w-fit rounded text-sm font-semibold tracking-wide text-emerald-700 uppercase hover:text-emerald-800 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
        >
          ClipIt Verified
        </Link>
        <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">Click on yourself</h1>
        <p className="max-w-2xl text-slate-600">
          We grabbed a frame from your film and boxed every person we found. Tap the box around you so ClipIt knows
          who to follow.
        </p>
      </header>

      {/* The video id comes from the URL, which isn't known at build time, so this part
          streams in after a skeleton instead of being prerendered. */}
      <Suspense fallback={<PickerSkeleton />}>
        <PlayerPicker />
      </Suspense>
    </main>
  );
}
