import Link from "next/link";
import type { ReactNode } from "react";
import { DemoChallenge } from "@/components/DemoChallenge";
import { DemoLink } from "@/components/DemoLink";
import { primaryButton } from "@/components/buttonStyles";

const lightButton =
  "inline-flex items-center justify-center rounded-lg border border-slate-500 px-5 py-3 font-semibold text-white transition hover:bg-slate-800 focus-visible:ring-4 focus-visible:ring-emerald-300 focus-visible:outline-none";

export default function Home() {
  return (
    <main className="flex flex-1 flex-col">
      <div className="bg-slate-900 text-white">
        <div className="mx-auto flex w-full max-w-5xl flex-col gap-6 px-5 pt-8 pb-32 sm:pt-10 sm:pb-40">
          <p className="text-sm font-semibold tracking-wide text-emerald-400 uppercase">ClipIt Verified</p>
          <h1 className="max-w-3xl text-4xl font-bold tracking-tight text-balance sm:text-6xl">
            Highlight reels a recruiter can actually trust.
          </h1>
          <p className="max-w-2xl text-lg text-slate-300">
            AI tools can now add a play that never happened to a highlight tape. ClipIt cuts a player&apos;s highlights
            from the full game film and gives every clip a signed link back to the original footage, so anyone can
            check it.
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <Link href="/upload" className={`${primaryButton} px-5 py-3 text-base`}>
              Upload game film
            </Link>
            {/* For recruiters and coaches who were sent a reel and want to know where it came from. */}
            <Link href="/check" className={lightButton}>
              Check a reel
            </Link>
          </div>
        </div>
      </div>

      <div className="mx-auto flex w-full max-w-5xl flex-col gap-16 px-5 pb-16">
        {/* Pulled up over the dark part, so the demo is the first thing you see after the headline. */}
        <div className="-mt-20 sm:-mt-28">
          <DemoChallenge />
        </div>

        <Section title="How it works">
          <ol className="grid gap-8 md:grid-cols-3">
            <Step number={1} title="Tap on yourself">
              <p>
                Upload the full game and tap the box around you. ClipIt follows you through the whole film, and finds
                you again when somebody runs in front of you.
              </p>
              <DemoLink page="track">See the tracking</DemoLink>
            </Step>
            <Step number={2} title="Pick your plays">
              <p>
                It looks for bursts of speed, the ball near you and a loud crowd, and suggests your biggest moments. You
                choose and trim them.
              </p>
              <DemoLink page="plays">See the plays it found</DemoLink>
            </Step>
            <Step number={3} title="Share a reel people can check">
              <p>
                The reel gets a signed record: which film it came from, where each clip starts and ends, and what every
                frame looks like.
              </p>
              <DemoLink page="verify">See the verify page</DemoLink>
            </Step>
          </ol>
        </Section>

        <Section title="What a check can and can't tell you">
          <div className="grid gap-4 md:grid-cols-2">
            <Card title="It can tell you">
              <li>Where in the full game film each clip was cut from.</li>
              <li>If footage was added, cut out, swapped or mirrored, and at which second.</li>
              <li>If the name on the title card was changed.</li>
              <li>If the signed record itself was touched.</li>
            </Card>
            <Card title="It can't tell you">
              <li>Who the player is. The name is what the person who made the reel typed in.</li>
              <li>If the game film was edited before it was uploaded. A film from the school or Hudl is the best start.</li>
              <li>If the sound was changed. Only the picture is compared.</li>
              <li>
                If an edit is tiny: one digit on the title card, a flash shorter than 0.15 seconds, or about a second
                swapped for nearly the same moment.
              </li>
              <li>If something small inside the picture was changed, like the ball or one player.</li>
              <li>Much about a cropped or filtered copy. ClipIt then says it can&apos;t tell.</li>
            </Card>
          </div>
        </Section>

        <Section title="Privacy">
          <ul className="grid gap-x-8 gap-y-4 text-slate-700 md:grid-cols-2">
            <Fact title="Verify pages are unlisted.">Only people who get the link can find one, and search engines are told to stay away.</Fact>
            <Fact title="The full game stays private.">A verify page shows only the seconds that are in the reel.</Fact>
            <Fact title="Checked videos are deleted.">A reel you upload to check is removed as soon as the check is done.</Fact>
            <Fact title="No outside AI service.">Finding and following players happens on the computer that runs ClipIt.</Fact>
            <Fact title="Other players can be blurred.">Leave the box ticked and your verify page blurs everybody except you and people right next to you. The reel you download still shows everybody.</Fact>
          </ul>
        </Section>
      </div>

      <footer className="border-t border-slate-200">
        <div className="mx-auto flex w-full max-w-5xl flex-wrap justify-between gap-3 px-5 py-6 text-sm text-slate-600">
          <p>Built for Cosmo Hacks 2026, High School division.</p>
          <a
            href="https://github.com/RadioactiveHRC/clipit"
            className="rounded font-semibold underline underline-offset-4 hover:text-slate-900 focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:outline-none"
          >
            Code on GitHub
          </a>
        </div>
      </footer>
    </main>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-6">
      <h2 className="text-2xl font-bold tracking-tight sm:text-3xl">{title}</h2>
      {children}
    </section>
  );
}

function Step({ number, title, children }: { number: number; title: string; children: ReactNode }) {
  return (
    <li className="flex flex-col gap-2 text-slate-600">
      <span aria-hidden="true" className="flex h-9 w-9 items-center justify-center rounded-full bg-emerald-600 font-bold text-white">
        {number}
      </span>
      <h3 className="text-lg font-bold text-slate-900">{title}</h3>
      {children}
    </li>
  );
}

function Card({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
      <h3 className="font-bold text-slate-900">{title}</h3>
      <ul className="mt-3 flex list-disc flex-col gap-2 pl-5 text-slate-700 marker:text-emerald-600">{children}</ul>
    </div>
  );
}

function Fact({ title, children }: { title: string; children: ReactNode }) {
  return (
    <li>
      <strong className="font-semibold text-slate-900">{title}</strong> {children}
    </li>
  );
}
