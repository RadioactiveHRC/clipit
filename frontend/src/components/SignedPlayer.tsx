import type { PlayerInfo } from "@/lib/api";

/**
 * What the signed record says about the athlete, big enough to compare with the video's title card.
 * Why ask people to compare? ClipIt spots a different name on the card, but a single changed digit is
 * too small to tell apart from a blurry copy. The signed details can't be changed, so they settle it.
 */
export function SignedPlayer({ player }: { player: PlayerInfo }) {
  const details: [label: string, value: string][] = [
    ["Name", player.name],
    ["Number", player.number ? `#${player.number}` : ""],
    ["Position", player.position],
    ["Class of", player.grad_year !== null ? String(player.grad_year) : ""],
  ];
  return (
    <div className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-4">
        {details.map(([label, value]) => (
          <div key={label} className="min-w-0">
            <dt className="text-sm text-slate-600">{label}</dt>
            <dd className={`text-lg break-words ${value ? "font-bold text-slate-900" : "text-slate-500"}`}>{value || "Not given"}</dd>
          </div>
        ))}
      </dl>
      <p className="text-sm text-slate-700">
        These details are signed. The title card in the video you were sent should say exactly the same. A small
        change, like one digit, can be too small for ClipIt to spot, so compare them yourself.
      </p>
      <p className="text-sm text-slate-700">
        The person who made the reel typed these details. ClipIt proves which game film the clips come from, not who
        the player is.
      </p>
    </div>
  );
}
