import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ClipIt Verified — highlight reels a recruiter can trust",
  description:
    "Auto-cut a player's highlights from full game film, with a signed, checkable link from every clip back to the original footage.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
