import { listOfClips, partlyLostClips } from "@/lib/blurMath";

// What we tell people about a blurred reel. Each of them sees something else, so each gets their own note.

/** On the reel page, for the athlete: this one isn't blurred, but the public one is. */
export function OwnerBlurNote({ sharpShares }: { sharpShares: number[] }) {
  const lost = partlyLostClips(sharpShares);
  return (
    <div className="flex flex-col gap-1.5 rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm text-slate-700">
      <p>
        <strong className="font-semibold text-slate-900">This is your own copy: nobody is blurred in it.</strong>{" "}
        People who open your link see the blurred one.
      </p>
      <p>
        Download it now. Later you can only get it in this browser or from your plays page, so bookmark your plays page.
      </p>
      {lost.length > 0 && (
        <p>
          We lost you for part of {listOfClips(lost)}, so you&apos;re blurred there too on the public page.
        </p>
      )}
    </div>
  );
}

/** On the reel page, for everybody else (or the athlete in another browser). */
export function VisitorBlurNote({ name }: { name: string }) {
  return (
    <p className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm text-slate-700">
      This is the blurred copy: only {name} is meant to be sharp. Is this your reel? Open it from your plays page to
      get the unblurred one.
    </p>
  );
}

/** On the public verify page: what is blurred, what that says, and what it doesn't. */
export function VerifyBlurNote() {
  return (
    <aside aria-label="About the blur" className="flex flex-col gap-1.5 rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm text-slate-700">
      <p>
        <strong className="font-semibold text-slate-900">
          This page is blurred, except around the player this reel follows.
        </strong>{" "}
        People right next to them or behind them can still be sharp, and where ClipIt lost the player, everyone is
        blurred. ClipIt doesn&apos;t check who anybody is.
      </p>
      <p>
        The signed record was made from the unblurred film, and &ldquo;Check a copy&rdquo; compares with that record.
        Small details are blurred here, so if they matter, ask the athlete for the original film.
      </p>
    </aside>
  );
}
