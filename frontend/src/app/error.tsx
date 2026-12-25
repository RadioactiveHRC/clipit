"use client"; // Next only accepts a client component here

import { useEffect } from "react";
import { primaryButton } from "@/components/buttonStyles";

/** The last safety net: shown when a page crashes. Expected problems have their own messages on each page. */
export default function ErrorPage({ error, retry }: { error: unknown; retry: () => void }) {
  useEffect(() => {
    console.error(error); // for us, in the browser's console. People only see the plain words below.
  }, [error]);

  return (
    <main className="mx-auto flex w-full max-w-2xl flex-1 flex-col items-start justify-center gap-4 px-5 py-10">
      <h1 className="text-3xl font-bold tracking-tight">Something went wrong on this page</h1>
      <p className="text-slate-600">Your films and reels are safe. Try again, or reload the page.</p>
      <button type="button" onClick={() => retry()} className={primaryButton}>
        Try again
      </button>
    </main>
  );
}
