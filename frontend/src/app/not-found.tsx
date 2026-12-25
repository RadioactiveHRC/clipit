import type { Metadata } from "next";
import Link from "next/link";
import { primaryButton, secondaryButton } from "@/components/buttonStyles";

export const metadata: Metadata = { title: "Page not found — ClipIt Verified" };

/** Shown for any address that isn't a page. (A reel id that doesn't exist is handled by the verify page.) */
export default function NotFound() {
  return (
    <main className="mx-auto flex w-full max-w-2xl flex-1 flex-col items-start justify-center gap-4 px-5 py-10">
      <h1 className="text-3xl font-bold tracking-tight">We can&apos;t find that page</h1>
      <p className="text-slate-600">
        The link may be cut off or mistyped. If somebody sent you a reel, you can still check the video itself.
      </p>
      <div className="flex flex-wrap gap-3">
        <Link href="/check" className={primaryButton}>
          Check a reel
        </Link>
        <Link href="/" className={secondaryButton}>
          Go to the home page
        </Link>
      </div>
    </main>
  );
}
