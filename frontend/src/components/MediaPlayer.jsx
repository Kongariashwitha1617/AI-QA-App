/**
 * MediaPlayer.jsx — native audio/video playback with programmatic seeking.
 *
 * What: loads the media via authenticated fetch -> Blob URL, then renders <audio>/<video>.
 * Why: HTML media tags can't send JWT headers in `src`, so we fetch manually.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { API_BASE_URL, getToken } from "../api.js";

function parseTimestampToSeconds(label) {
  if (!label) return null;
  const parts = String(label)
    .split(":")
    .map((x) => Number(x));
  if (parts.some((n) => Number.isNaN(n))) return null;
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  return null;
}

export default function MediaPlayer({ fileId, kind, jumpEvent }) {
  const ref = useRef(null);
  const [src, setSrc] = useState("");
  const [err, setErr] = useState("");

  const isVideo = useMemo(() => kind === "video", [kind]);

  useEffect(() => {
    let objectUrl = "";
    let cancelled = false;

    async function load() {
      setErr("");
      setSrc("");
      if (!fileId) return;

      try {
        const res = await fetch(`${API_BASE_URL}/upload/file/${fileId}`, {
          headers: { Authorization: `Bearer ${getToken()}` },
        });
        if (!res.ok) {
          const text = await res.text();
          throw new Error(text || `Download failed (${res.status})`);
        }
        const blob = await res.blob();
        objectUrl = URL.createObjectURL(blob);
        if (!cancelled) setSrc(objectUrl);
      } catch (e) {
        if (!cancelled) setErr(e?.message || "Could not load media");
      }
    }

    load();
    return () => {
      cancelled = true;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [fileId]);

  useEffect(() => {
    const label = jumpEvent?.label;
    if (!label || !src) return;
    const el = ref.current;
    if (!el) return;
    const sec = parseTimestampToSeconds(label);
    if (sec == null) return;

    const applySeek = () => {
      try {
        el.currentTime = sec;
      } catch {
        /* ignore seek-before-ready */
      }
    };

    applySeek();
    /* `canplay` may fire repeatedly during buffering; `{ once: true }` avoids seek fights / scrubber flicker. */
    el.addEventListener("loadedmetadata", applySeek, { once: true });
    el.addEventListener("canplay", applySeek, { once: true });
  }, [jumpEvent, src]);

  if (!fileId) return <div className="text-sm text-slate-500">Select an audio/video file to preview.</div>;
  if (err) return <div className="text-sm text-red-300">{err}</div>;
  if (!src) return <div className="text-sm text-slate-400">Loading media…</div>;

  return isVideo ? (
    <video ref={ref} className="w-full rounded-lg border border-slate-800" controls src={src} />
  ) : (
    <audio ref={ref} className="w-full" controls src={src} />
  );
}
