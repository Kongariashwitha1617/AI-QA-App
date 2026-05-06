/**
 * SummaryPanel.jsx — asks the backend to summarize the current document/transcript.
 *
 * What: calls POST /summarize and renders bullet text returned by GPT.
 * Why: summarization is a required feature in the assignment PDF.
 */
import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";

export default function SummaryPanel({ fileId }) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [fromCache, setFromCache] = useState(false);
  const inFlightRef = useRef(false);

  useEffect(() => {
    setText("");
    setFromCache(false);
    setError("");
  }, [fileId]);

  async function run(regenerate = false) {
    if (inFlightRef.current) return;
    setError("");
    setFromCache(false);
    if (!regenerate) {
      setText("");
    }
    if (!fileId) return;
    inFlightRef.current = true;
    setBusy(true);
    try {
      const res = await api.post("/summarize", { file_id: fileId, regenerate });
      setText(res.data?.summary || "");
      setFromCache(Boolean(res.data?.cached));
    } catch (e) {
      const msg = e?.response?.data?.detail || e?.message || "Summarize failed";
      if (e?.response?.status === 401) {
        setError("Session expired. Please login again.");
      } else {
        setError(String(msg));
      }
    } finally {
      inFlightRef.current = false;
      setBusy(false);
    }
  }

  return (
    <div className="panel-pad rounded-xl border border-slate-800 bg-slate-900/40">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div className="text-sm font-semibold text-slate-200">Summary</div>
        <div className="flex w-full flex-col gap-2 sm:w-auto sm:flex-row">
          <button
            type="button"
            onClick={() => run(false)}
            disabled={!fileId || busy}
            className="tap-target w-full rounded-lg bg-emerald-600 px-3 py-2 text-sm font-semibold text-white disabled:opacity-40 sm:w-auto"
          >
            {busy ? "Summarizing…" : "Summarize"}
          </button>
          <button
            type="button"
            onClick={() => run(true)}
            disabled={!fileId || busy}
            className="tap-target w-full rounded-lg border border-slate-600 bg-slate-800/60 px-3 py-2 text-sm font-semibold text-slate-200 disabled:opacity-40 sm:w-auto"
          >
            Regenerate
          </button>
        </div>
      </div>

      {error ? <div className="mt-3 text-sm text-red-300">{error}</div> : null}

      {fromCache && text ? (
        <div className="mt-2 text-xs text-slate-500">Showing cached summary for this file (content unchanged).</div>
      ) : null}

      {text ? (
        <pre className="mt-3 max-h-[200px] overflow-y-auto whitespace-pre-wrap rounded-lg bg-slate-950/40 p-3 text-sm text-slate-200 sm:max-h-none">{text}</pre>
      ) : (
        <div className="mt-3 text-sm text-slate-500">No summary yet.</div>
      )}
    </div>
  );
}
