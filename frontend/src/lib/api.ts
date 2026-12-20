// Everything the website needs to talk to the ClipIt backend lives here, so the
// pages never build URLs or parse errors by hand.

// Where the backend runs. NEXT_PUBLIC_ means Next.js copies it into the browser bundle.
export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");

// ---- Types: these must match the backend's JSON exactly (snake_case keys). ----

/** A person the detector found in one frame. Coordinates are pixels in the original video. */
export type Box = {
  id: number; // index within this frame
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  conf: number; // 0..1, how sure the detector is
};

/** The player the user clicked on, and the moment they clicked. */
export type Selection = {
  t: number;
  box: Box;
};

export type VideoMeta = {
  id: string;
  filename: string;
  sha256: string;
  size_bytes: number;
  duration: number; // seconds
  fps: number;
  width: number;
  height: number;
  uploaded_at: string; // ISO 8601 UTC
  selection: Selection | null;
};

export type FrameDetections = {
  t: number; // the time the server actually used (it clamps to the video length)
  width: number;
  height: number;
  image_url: string; // absolute URL to the JPEG
  boxes: Box[];
};

export type UploadConfig = {
  max_upload_mb: number;
  accepted: string[];
};

// Used when the backend is not running, so the upload page can still explain the rules.
export const DEFAULT_CONFIG: UploadConfig = { max_upload_mb: 2048, accepted: [".mp4", ".mov"] };

// ---- Milestone 3: tracking ----

/** A box as a list of corners: [x1, y1, x2, y2] in original video pixels. */
export type BoxCorners = [number, number, number, number];

/**
 * Where a track point came from:
 * anchor = a moment you confirmed yourself, tracker = the tracker kept the same id,
 * reacquired = we lost you and found you again by jersey color, lost = we don't know where you are.
 */
export type TrackSource = "anchor" | "tracker" | "reacquired" | "lost";

/** Where the followed player is at one sampled moment (about 10 per second). */
export type TrackPoint = {
  t: number;
  box: BoxCorners | null; // null when source is "lost"
  conf: number;
  track_id: number | null;
  source: TrackSource;
};

export type TrackSummary = {
  coverage: number; // 0..1, the share of sampled moments where we know where you are
  reacquisitions: number; // how many times we lost you and found you again
  lost_segments: [number, number][]; // [first lost t, last lost t] for each gap
};

/** A moment you confirmed ("that's me here"). The first one is your pick from the select page. */
export type Anchor = {
  t: number;
  box: BoxCorners;
};

export type Track = {
  sample_fps: number;
  width: number;
  height: number;
  anchors: Anchor[];
  points: TrackPoint[]; // sorted by t
  summary: TrackSummary;
};

export type JobStatus = "queued" | "running" | "done" | "error";

/** A slow task the server runs in the background (the tracking pass, the debug video). */
export type Job = {
  name: string;
  status: JobStatus;
  progress: number; // 0..1
  message: string;
  eta_seconds: number | null;
  started_at: string | null;
  finished_at: string | null;
  error: string | null;
};

/** Everyone the tracking pass saw at one sampled moment. Used by "Fix the track here". */
export type FrameTracks = {
  t: number; // the sampled moment closest to the time we asked for
  width: number;
  height: number;
  people: { id: number; box: BoxCorners; conf: number; track_id: number | null }[];
};

/** Jobs that are still going, so the page should keep asking how they're doing. */
export function isJobActive(job: Job): boolean {
  return job.status === "queued" || job.status === "running";
}

// ---- Errors ----

/** status 0 means we never reached the server (it is off, or the network is down). */
export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

const BACKEND_DOWN =
  `Can't reach the ClipIt server at ${API_URL}. ` + `Start the backend with "make backend", then try again.`;

/** Turns any thrown value into a sentence we can show the user. */
export function describeError(err: unknown): string {
  if (err instanceof Error && err.message) return err.message;
  return "Something went wrong. Please try again.";
}

/** FastAPI sends {detail: "..."}, or a list of problems for bad input. Pull out readable text. */
function detailFrom(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail)) {
    const messages = detail.map((d) => (d as { msg?: unknown })?.msg).filter((m) => typeof m === "string");
    if (messages.length > 0) return messages.join("; ");
  }
  if (status === 413) return "That file is too big for the server.";
  return `The server had a problem (error ${status}).`;
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

/** A small wrapper around fetch: JSON in, JSON out, friendly errors. */
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { cache: "no-store", ...init });
  } catch {
    // fetch only throws when there is no HTTP response at all.
    throw new ApiError(BACKEND_DOWN, 0);
  }
  const body = parseJson(await res.text());
  if (!res.ok) throw new ApiError(detailFrom(body, res.status), res.status);
  return body as T;
}

const videoPath = (id: string) => `/api/videos/${encodeURIComponent(id)}`;

// ---- Helpers, one per backend endpoint ----

export function getConfig(): Promise<UploadConfig> {
  return request<UploadConfig>("/api/config");
}

export function getVideo(id: string): Promise<VideoMeta> {
  return request<VideoMeta>(videoPath(id));
}

/** Grab the frame at time t (seconds) and find every person in it. */
export function getFrame(id: string, t: number): Promise<FrameDetections> {
  // The server caches frames to the nearest 0.1 s, so round the same way.
  const rounded = Math.round(t * 10) / 10;
  return request<FrameDetections>(`${videoPath(id)}/frame?t=${rounded}`);
}

export function saveSelection(id: string, t: number, boxId: number): Promise<VideoMeta> {
  return request<VideoMeta>(`${videoPath(id)}/selection`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ t, box_id: boxId }),
  });
}

/**
 * Upload a video file. We use XMLHttpRequest instead of fetch because only XHR
 * reports upload progress, which we need for a real percentage bar.
 * onProgress gets 0..100; it reaches 100 once the file is sent and the server starts checking it.
 */
export function uploadVideo(
  file: File,
  onProgress: (percent: number) => void,
  signal?: AbortSignal,
): Promise<VideoMeta> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_URL}/api/videos`);

    xhr.upload.onprogress = (event) => {
      // floor, not round, so we never show 100% before the last byte is sent.
      if (event.lengthComputable) onProgress(Math.floor((event.loaded / event.total) * 100));
    };
    xhr.upload.onload = () => onProgress(100);

    xhr.onload = () => {
      const body = parseJson(xhr.responseText);
      if (xhr.status === 201 || xhr.status === 200) resolve(body as VideoMeta);
      else reject(new ApiError(detailFrom(body, xhr.status), xhr.status));
    };
    xhr.onerror = () => reject(new ApiError(BACKEND_DOWN, 0));
    xhr.onabort = () => reject(new DOMException("Upload canceled", "AbortError"));

    signal?.addEventListener("abort", () => xhr.abort(), { once: true });

    const form = new FormData();
    form.append("file", file); // the backend reads the field named "file"
    xhr.send(form);
  });
}

/** True when the error came from the user pressing Cancel. */
export function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

/** True when the server answered "404 not found" (for example: no track yet). */
export function isNotFound(err: unknown): boolean {
  return err instanceof ApiError && err.status === 404;
}

// ---- Milestone 3 helpers ----

/** The original upload, for the <video> player. The server supports seeking (Range requests). */
export function sourceUrl(id: string): string {
  return `${API_URL}${videoPath(id)}/source`;
}

/**
 * Start following the picked player. If the slow detection pass already ran, the
 * server re-follows instantly and the job comes back already "done".
 */
export function startTracking(id: string): Promise<Job> {
  return request<Job>(`${videoPath(id)}/track`, { method: "POST" });
}

/** How a background job ("track" or "debug") is going. 404 means it was never started. */
export function getJob(id: string, name: string): Promise<Job> {
  return request<Job>(`${videoPath(id)}/jobs/${encodeURIComponent(name)}`);
}

export function getTrack(id: string): Promise<Track> {
  return request<Track>(`${videoPath(id)}/track`);
}

/** Who the tracking pass saw near time t. No new AI work, so it's fast. */
export function getTracksAt(id: string, t: number): Promise<FrameTracks> {
  return request<FrameTracks>(`${videoPath(id)}/tracks-at?t=${encodeURIComponent(String(t))}`);
}

/** "That's me" at time t: person_id is FrameTracks.people[].id. Returns the re-followed track. */
export function addAnchor(id: string, t: number, personId: number): Promise<Track> {
  return request<Track>(`${videoPath(id)}/anchors`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ t, person_id: personId }),
  });
}

/** Undo a fix. The first anchor (your original pick) can't be removed here. */
export function removeAnchor(id: string, t: number): Promise<Track> {
  return request<Track>(`${videoPath(id)}/anchors?t=${encodeURIComponent(String(t))}`, { method: "DELETE" });
}

/** Render a video with the tracking drawn on it, so you can check it frame by frame. */
export function startDebugVideo(id: string): Promise<Job> {
  return request<Job>(`${videoPath(id)}/debug-video`, { method: "POST" });
}

/**
 * Link to the rendered debug video. Pass the job's finished_at as `version` so the
 * browser fetches the new file after a re-render instead of showing its cached copy.
 */
export function debugVideoUrl(id: string, version?: string | null): string {
  const url = `${API_URL}${videoPath(id)}/debug.mp4`;
  return version ? `${url}?v=${encodeURIComponent(version)}` : url;
}
