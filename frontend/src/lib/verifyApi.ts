// Milestone 5: talking to the backend's verification endpoints.
// It lives apart from api.ts (which is nearly full) but reuses its fetch helpers and error handling.

import {
  API_URL,
  ApiError,
  BACKEND_DOWN,
  detailFrom,
  isValidReelId,
  parseJson,
  request,
  type PlayerInfo,
} from "@/lib/api";

// ---- Types: these must match the backend's JSON exactly (snake_case keys). ----

/** One picture fingerprint the server took from the ORIGINAL game film. phash = 16 hex characters. */
export type ManifestFrame = { source_t: number; reel_t: number; phash: string };

export type ManifestClip = {
  index: number; // 0 = the first clip
  source_start: number; // seconds in the full game film
  source_end: number;
  reel_start: number; // seconds in the reel
  reel_end: number;
  frames: ManifestFrame[];
};

/** The record ClipIt signs when it makes a reel. Changing any part of it breaks the signature. */
export type Manifest = {
  version: number;
  kind: string; // "clipit-reel-manifest"
  reel_id: string;
  created_at: string; // ISO 8601 UTC, when the reel was made
  signed_at: string;
  player: PlayerInfo;
  source: { sha256: string; duration: number; width: number; height: number; fps: number };
  reel: {
    sha256: string;
    duration: number;
    width: number;
    height: number;
    title_card_seconds: number;
    badge: { x: number; y: number; w: number; h: number }; // fractions of the frame
    fps: number;
    title_card: { phash: string; picture: string }; // the card with the athlete's name (picture: base64)
    frame_phashes: string[][]; // frame_phashes[n][k] = frame k of clip n, 16 hex characters each
    // A tiny gray picture of every `every_frames`-th frame: pictures[n] = all of clip n's, size x size bytes each,
    // as base64. Reels made before January 2027 don't have them.
    moments?: { size: number; every_frames: number; pictures: string[] };
  };
  hashing: { algorithm: string; every_seconds: number; masked: string; match_threshold: number };
  clips: ManifestClip[];
};

/** One clip on the public verify page, with a link to the matching piece of the full game film. */
export type VerifyClip = {
  index: number;
  source_start: number;
  source_end: number;
  reel_start: number;
  reel_end: number;
  source_video_url: string; // a path on the API, like "/api/verify/<id>/source/0.mp4"
};

/** GET /api/verify/{reel_id}: everything the public verify page shows. */
export type VerifyInfo = {
  reel_id: string;
  signature_valid: boolean; // checked again by the server on every request
  signature: string; // base64
  key_fingerprint: string; // 16 hex characters, so people can compare keys at a glance
  manifest: Manifest;
  reel_video_url: string; // a path on the API
  clips: VerifyClip[];
  blur_others: boolean; // the videos on this page are blurred copies: only the athlete is sharp
};

/**
 * What "Check a reel" decided (only the picture is compared, not the sound):
 * verified = every clip and the title card match, and nothing else is in the file,
 * partial = everything in the file checks out, but clips are missing or cut short, or the title card
 *           can't be compared (the page then asks people to read it themselves),
 * altered = a clip or the title card was changed, or the file has footage that isn't part of the reel,
 * not_found = none of the reel's clips are in the file,
 * unclear = we can't tell: the whole picture was changed, or the file fits several athletes' reels.
 */
export type CheckVerdict = "verified" | "partial" | "altered" | "not_found" | "unclear";
/** trimmed = what the file has of the clip matches, but its start or end was cut off. */
export type CheckClipStatus = "match" | "trimmed" | "altered" | "missing";

export type CheckClip = {
  index: number;
  status: CheckClipStatus;
  source_start: number; // where the signed record says this clip comes from in the full game
  source_end: number;
  found_start: number | null; // where we found it in YOUR file (null when missing)
  found_end: number | null;
  checked: number; // how many of the record's checkpoints (one every half second) we could compare
  passed: number; // how many of them matched (every frame is compared; these are the ones you can look up)
  altered_at: number[]; // times in YOUR file where the picture stops matching or was cut (at most 20)
};

/** Is the title card the one ClipIt drew for this reel? unclear = too blurry, cropped or covered to compare,
 *  cut = that card isn't in the file (it was cut off, or another one is there). */
export type TitleCardCheck = {
  status: "match" | "changed" | "unclear" | "cut";
  start: number | null;
  end: number | null;
};

export type CheckResult = {
  verdict: CheckVerdict;
  reel_id: string | null; // which signed reel this is (null when nothing matched)
  exact_copy: boolean; // byte-for-byte the same file ClipIt made
  signature_valid: boolean | null; // false: the signed record was changed, so nothing here can be trusted
  threshold: number; // how many of the 64 fingerprint bits may differ for "same picture"
  upload: { duration: number; width: number; height: number };
  player: PlayerInfo | null; // the athlete the signed reel belongs to (null when nothing matched)
  title_card: TitleCardCheck | null;
  clips: CheckClip[];
  unexplained: [number, number][]; // stretches of YOUR file that aren't part of the signed reel
  summary: string; // the verdict in one or two plain sentences, ready to show
};

// ---- Links ----

const verifyPath = (reelId: string) => `/api/verify/${encodeURIComponent(reelId)}`;

/** The server sends paths like "/api/reels/<id>/reel.mp4". Turn them into full addresses. */
export function apiFileUrl(path: string): string {
  return `${API_URL}${path.startsWith("/") ? path : `/${path}`}`;
}

/** The signed record, its signature and the public key in one file, so anyone can check it offline. */
export function manifestDownloadUrl(reelId: string): string {
  return `${API_URL}${verifyPath(reelId)}/manifest.json`;
}

export function publicKeyUrl(): string {
  return `${API_URL}/api/public-key`;
}

// ---- Requests ----

export function getVerifyInfo(reelId: string): Promise<VerifyInfo> {
  return request<VerifyInfo>(verifyPath(reelId));
}

// The server's rules for "Check a reel" uploads. It checks again; this only saves a wasted upload.
export const CHECK_MAX_MB = 500;
export const CHECK_ACCEPTED = [".mp4", ".mov", ".m4v", ".webm"];

/** A sentence saying what's wrong with the chosen file, or null if it looks fine. */
export function checkFileProblem(file: File): string | null {
  const name = file.name.toLowerCase();
  if (!CHECK_ACCEPTED.some((ext) => name.endsWith(ext))) {
    return `"${file.name}" isn't a video we can check. Please choose an MP4, MOV, M4V or WebM file.`;
  }
  if (file.size === 0) return "That file is empty. Please choose another one.";
  if (file.size > CHECK_MAX_MB * 1024 * 1024) return `That file is too big. The limit is ${CHECK_MAX_MB} MB.`;
  return null;
}

/**
 * Upload a video and ask the server whether it matches a signed reel. Leave reelId null and the
 * server works out which reel it is. Uses XMLHttpRequest (like uploadVideo) because only XHR reports
 * upload progress. onProgress gets 0..100; after 100 the server is still comparing frames.
 */
export function checkReel(
  file: File,
  reelId: string | null,
  onProgress: (percent: number) => void,
  signal?: AbortSignal,
): Promise<CheckResult> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_URL}/api/check`);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(Math.floor((event.loaded / event.total) * 100));
    };
    xhr.upload.onload = () => onProgress(100);

    xhr.onload = () => {
      const body = parseJson(xhr.responseText);
      if (xhr.status === 200) resolve(body as CheckResult);
      else reject(new ApiError(detailFrom(body, xhr.status), xhr.status));
    };
    xhr.onerror = () => reject(new ApiError(BACKEND_DOWN, 0));
    xhr.onabort = () => reject(new DOMException("Check canceled", "AbortError"));

    signal?.addEventListener("abort", () => xhr.abort(), { once: true });

    const form = new FormData();
    form.append("file", file);
    if (reelId) form.append("reel_id", reelId);
    xhr.send(form);
  });
}

// ---- Reading a pasted reel link ----

// A verify link ends in v/ and the 10-character reel id, maybe followed by ?, # or /.
const LINK_PATTERN = /(?:^|\/)v\/([a-z0-9]{10})(?:[/?#].*)?$/;

/**
 * Accepts a bare id ("abc123defg") or a pasted link ("localhost:3000/v/abc123defg",
 * "https://clipit.example/v/abc123defg?from=email"). Returns the id, or null if there isn't one.
 */
export function reelIdFromText(text: string): string | null {
  const cleaned = text.trim().toLowerCase(); // ids are lowercase; people sometimes type capitals
  if (isValidReelId(cleaned)) return cleaned;
  return LINK_PATTERN.exec(cleaned)?.[1] ?? null;
}
