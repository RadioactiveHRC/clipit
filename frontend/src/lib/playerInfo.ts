// The name, number, position and class year on the reel's title card.
// These rules mirror the backend's, so we can point at the exact field before sending anything.
// The backend checks again, and it never puts this text into an ffmpeg command: it draws it with Pillow.

import type { PlayerInfo } from "@/lib/api";

export const MIN_GRAD_YEAR = 2020;
export const MAX_GRAD_YEAR = 2040;
const MAX_NAME = 40;
const MAX_POSITION = 24;

/** What the form fields hold: always text, even the year ("" means not set). */
export type PlayerForm = { name: string; number: string; position: string; grad_year: string };
export type PlayerErrors = Partial<Record<keyof PlayerForm, string>>;

export const EMPTY_FORM: PlayerForm = { name: "", number: "", position: "", grad_year: "" };

// \p{L} = a letter in any language, \p{M} = accent marks that attach to a letter.
const NAME_PATTERN = /^[\p{L}\p{M} .'-]+$/u;
const POSITION_PATTERN = /^[\p{L}\p{M} /-]*$/u;
const NUMBER_PATTERN = /^[0-9]{0,3}$/;
// The title card's font (DejaVu) can draw these alphabets. It has no Chinese, Japanese, Korean or
// Indian letters, and the server can't write Arabic or Hebrew right to left. The server checks the
// font letter by letter; this is the same rule, close enough to warn you before you send.
const DRAWABLE_PATTERN =
  /^[\p{Script=Latin}\p{Script=Greek}\p{Script=Cyrillic}\p{Script=Armenian}\p{Script=Georgian}\P{L}]*$/u;
const CANT_DRAW = "We can't draw some of these letters on the title card yet. Please use Latin, Greek or Cyrillic letters.";

/**
 * Tidy typed text the same way the server does: drop invisible control and formatting characters
 * (a right-to-left override can make text show backwards), turn a phone's curly apostrophe (’)
 * into a plain one, join accents to their letters (NFC), squeeze repeated spaces, trim the ends.
 * Tabs and line breaks count as spaces: text pasted from a spreadsheet has them between two words.
 */
export function cleanText(text: string): string {
  return text
    .replace(/[\t\n\v\f\r]/g, " ")
    .replace(/[\p{Cc}\p{Cf}]/gu, "")
    .replace(/[\u2018\u2019]/g, "'")
    .normalize("NFC")
    .replace(/\s+/gu, " ")
    .trim();
}

/** Count characters the way people do (an emoji or accented letter is one), not JavaScript's way. */
function charCount(text: string): number {
  return [...text].length;
}

export function toForm(player: PlayerInfo | null): PlayerForm {
  if (!player) return EMPTY_FORM;
  return {
    name: player.name,
    number: player.number,
    position: player.position,
    grad_year: player.grad_year === null ? "" : String(player.grad_year),
  };
}

export type PlayerCheck = { player: PlayerInfo; errors: PlayerErrors };

/** Clean every field and list what's wrong. `errors` is empty when the player is ready to send. */
export function checkPlayer(form: PlayerForm): PlayerCheck {
  const name = cleanText(form.name);
  const number = cleanText(form.number);
  const position = cleanText(form.position);
  const yearText = cleanText(form.grad_year);
  const errors: PlayerErrors = {};

  if (!name) errors.name = "Enter your name. It goes on the title card.";
  else if (charCount(name) > MAX_NAME) errors.name = `Keep your name to ${MAX_NAME} characters or fewer.`;
  else if (!NAME_PATTERN.test(name) || !/\p{L}/u.test(name)) errors.name = "Use letters, spaces, and . ' - only.";
  else if (!DRAWABLE_PATTERN.test(name)) errors.name = CANT_DRAW;

  if (!NUMBER_PATTERN.test(number)) errors.number = "Use up to 3 digits, like 23. Leave it empty if you don't have one.";

  if (charCount(position) > MAX_POSITION) errors.position = `Keep the position to ${MAX_POSITION} characters or fewer.`;
  else if (!POSITION_PATTERN.test(position)) errors.position = "Use letters, spaces, / and - only, like Point Guard or G/F.";
  else if (!DRAWABLE_PATTERN.test(position)) errors.position = CANT_DRAW;

  let gradYear: number | null = null;
  if (yearText) {
    gradYear = Number(yearText);
    if (!Number.isInteger(gradYear) || gradYear < MIN_GRAD_YEAR || gradYear > MAX_GRAD_YEAR) {
      errors.grad_year = `Pick a year from ${MIN_GRAD_YEAR} to ${MAX_GRAD_YEAR}.`;
      gradYear = null;
    }
  }

  return { player: { name, number, position, grad_year: gradYear }, errors };
}

/** "#23 · Point Guard · Class of 2027", skipping the parts that are empty. Same line as the title card. */
export function playerTagline(player: PlayerInfo): string {
  const parts = [
    player.number ? `#${player.number}` : "",
    player.position,
    player.grad_year !== null ? `Class of ${player.grad_year}` : "",
  ];
  return parts.filter(Boolean).join(" · ");
}
