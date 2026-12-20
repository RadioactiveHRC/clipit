import type { VideoMeta } from "@/lib/api";
import { formatClock } from "@/lib/format";

/** File name, fingerprint, length and size of the uploaded game film. */
export function VideoFacts({ video }: { video: VideoMeta }) {
  return (
    <section aria-label="About this video" className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <dl className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm sm:grid-cols-4">
        <div className="col-span-2 min-w-0 sm:col-span-1">
          <dt className="text-slate-500">File</dt>
          <dd className="truncate font-medium text-slate-900" title={video.filename}>
            {video.filename}
          </dd>
        </div>
        <div>
          <dt className="text-slate-500">Fingerprint</dt>
          <dd className="font-mono font-medium text-slate-900" title={`SHA-256: ${video.sha256}`}>
            {video.sha256.slice(0, 12)}
          </dd>
        </div>
        <div>
          <dt className="text-slate-500">Length</dt>
          <dd className="font-medium text-slate-900">{formatClock(video.duration)}</dd>
        </div>
        <div>
          <dt className="text-slate-500">Resolution</dt>
          <dd className="font-medium text-slate-900">
            {video.width}×{video.height}
          </dd>
        </div>
      </dl>
      <p className="mt-3 text-xs text-slate-500">
        The fingerprint is the start of the file&apos;s SHA-256 hash. Change a single byte of the video and it
        changes completely, which is how clips will be checked against the original later.
      </p>
    </section>
  );
}
