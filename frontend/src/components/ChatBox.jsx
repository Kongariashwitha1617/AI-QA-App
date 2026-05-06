/**
 * ChatBox.jsx — asks questions and renders streamed answers (Server-Sent Events).
 *
 * What: POST /chat/stream and parses `event: meta|token|error|done`.
 * Why: the assignment requires streaming chat + timestamp metadata for media Q&A.
 */
import { useMemo, useRef, useState } from "react";
import { API_BASE_URL, getToken } from "../api.js";

function parseSseBlocks(buffer) {
  const blocks = buffer.split("\n\n");
  const complete = blocks.slice(0, -1);
  const rest = blocks[blocks.length - 1] || "";
  return { complete, rest };
}

export default function ChatBox({ fileId, onAnswerMeta }) {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const inFlightRef = useRef(false);

  const canAsk = useMemo(() => Boolean(fileId) && question.trim().length > 0 && !busy, [fileId, question, busy]);

  async function ask() {
    // React state updates are async; this ref prevents same-tick double clicks from spawning a second request.
    if (inFlightRef.current) return;
    setError("");
    setAnswer("");
    if (!canAsk) return;

    inFlightRef.current = true;
    setBusy(true);
    try {
      const res = await fetch(`${API_BASE_URL}/chat/stream`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${getToken()}`,
        },
        body: JSON.stringify({ file_id: fileId, message: question }),
      });

      if (!res.ok || !res.body) {
        const t = await res.text();
        throw new Error(t || `Chat failed (${res.status})`);
      }

      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buffer = "";
      let assembled = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += dec.decode(value, { stream: true });

        const { complete, rest } = parseSseBlocks(buffer);
        buffer = rest;

        for (const block of complete) {
          const lines = block.split("\n").filter(Boolean);
          let event = "message";
          let dataRaw = "";

          for (const line of lines) {
            if (line.startsWith("event:")) event = line.slice(6).trim();
            if (line.startsWith("data:")) dataRaw += line.slice(5).trim();
          }

          if (event === "meta") {
            try {
              const meta = JSON.parse(dataRaw);
              if (onAnswerMeta) onAnswerMeta(meta);
            } catch {
              // If meta isn't JSON, ignore rather than breaking the stream.
            }
          }

          if (event === "token") {
            try {
              const payload = JSON.parse(dataRaw);
              const piece = payload?.t || "";
              assembled += piece;
              setAnswer(assembled);
            } catch {
              // Ignore malformed token frames.
            }
          }

          if (event === "error") {
            throw new Error(dataRaw || "Model error");
          }
        }
      }
    } catch (e) {
      const msg = e?.message || "Chat failed";
      if (String(msg).includes("401")) {
        setError("Session expired. Please login again.");
      } else {
        setError(msg);
      }
    } finally {
      inFlightRef.current = false;
      setBusy(false);
    }
  }

  return (
    <div className="panel-pad rounded-xl border border-slate-800 bg-slate-900/40">
      <div className="text-sm font-semibold text-slate-200">Chat</div>

      <textarea
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        className="mt-3 min-h-[80px] w-full resize-y rounded-lg border border-slate-800 bg-slate-950/40 p-3 text-sm text-slate-100"
        rows={3}
        placeholder="Ask a question about the selected file…"
      />

      <button
        type="button"
        disabled={!canAsk}
        onClick={ask}
        className="tap-target mt-3 w-full rounded-lg bg-indigo-600 px-3 py-2 text-sm font-semibold text-white disabled:opacity-40 sm:w-auto"
      >
        {busy ? "Thinking…" : "Ask (streamed)"}
      </button>

      {error ? <div className="mt-3 text-sm text-red-300">{error}</div> : null}

      {answer ? (
        <div className="mt-3 max-h-[300px] overflow-y-auto rounded-lg bg-slate-950/40 p-3 text-sm text-slate-100 sm:max-h-none">
          <div className="text-xs text-slate-500">Answer</div>
          <div className="mt-2 whitespace-pre-wrap">{answer}</div>
        </div>
      ) : (
        <div className="mt-3 text-sm text-slate-500">No answer yet.</div>
      )}
    </div>
  );
}
