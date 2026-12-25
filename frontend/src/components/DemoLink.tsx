"use client";

import Link from "next/link";
import { useDemo, type Demo } from "@/lib/demo";

const PAGES = {
  track: (demo: Demo) => `/videos/${demo.video_id}/track`,
  plays: (demo: Demo) => `/videos/${demo.video_id}/plays`,
  verify: (demo: Demo) => `/v/${demo.reel_id}`,
};

/** A link into the demo game. Shows nothing until there is a demo to look at. */
export function DemoLink({ page, children, className }: { page: keyof typeof PAGES; children: string; className?: string }) {
  const state = useDemo();
  if (state.kind !== "ready") return null;
  return (
    <Link
      href={PAGES[page](state.demo)}
      className={
        className ??
        "w-fit rounded font-semibold text-emerald-700 underline underline-offset-4 hover:text-emerald-800 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
      }
    >
      {children}
    </Link>
  );
}
