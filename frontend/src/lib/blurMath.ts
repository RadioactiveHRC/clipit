// Small decisions about a blurred reel. No page or network in here.

/** The clips (1 = the first) in which the athlete is blurred too for more than a fifth of the time. */
export function partlyLostClips(sharpShares: number[]): number[] {
  return sharpShares.flatMap((share, index) => (share < 0.8 ? [index + 1] : []));
}

/** [2] -> "clip 2", [1, 3] -> "clips 1 and 3" */
export function listOfClips(numbers: number[]): string {
  const list = new Intl.ListFormat("en").format(numbers.map(String));
  return `${numbers.length === 1 ? "clip" : "clips"} ${list}`;
}
