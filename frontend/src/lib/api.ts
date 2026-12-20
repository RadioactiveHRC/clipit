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
