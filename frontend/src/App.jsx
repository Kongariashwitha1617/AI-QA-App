/**
 * App.jsx — top-level layout: auth, uploads, chat, media, summary.
 *
 * What: holds JWT auth state, file selection, and "jump to timestamp" UI wiring.
 * Why: keeps child components mostly "dumb" and easy to read for beginners.
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, clearToken, getToken, setToken } from "./api.js";
import ChatBox from "./components/ChatBox.jsx";
import FileUpload from "./components/FileUpload.jsx";
import MediaPlayer from "./components/MediaPlayer.jsx";
import SummaryPanel from "./components/SummaryPanel.jsx";

export default function App() {
  const [token, setTok] = useState(getToken());
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [mode, setMode] = useState("login"); // login | register

  const [files, setFiles] = useState([]);
  const [selectedId, setSelectedId] = useState(null);

  const [playLabel, setPlayLabel] = useState(null);
  /** `{ label, nonce }` so repeated clicks (same MM:SS) still trigger seek, and media can decode first. */
  const [jumpEvent, setJumpEvent] = useState(null);

  const selected = useMemo(() => files.find((f) => f.id === selectedId) || null, [files, selectedId]);

  useEffect(() => {
    setPlayLabel(null);
    setJumpEvent(null);
  }, [selectedId]);

  const refreshFiles = useCallback(async () => {
    try {
      const res = await api.get("/upload/list");
      const list = res.data || [];
      setFiles(list);
      setSelectedId((cur) => {
        if (cur && list.some((x) => x.id === cur)) return cur;
        return list[0]?.id ?? null;
      });
    } catch (e) {
      const status = e?.response?.status;
      // Only log out for auth failures. Other errors (429/500/network) should not destroy the session.
      if (status === 401 || status === 403) {
        clearToken();
        setTok("");
      }
    }
  }, []);

  const deleteUpload = useCallback(
    async (f) => {
      if (!window.confirm(`Remove "${f.original_name}"? This cannot be undone.`)) return;
      try {
        await api.delete(`/upload/${f.id}`);
        await refreshFiles();
      } catch (e) {
        const msg = e?.response?.data?.detail || e?.message || "Delete failed";
        window.alert(String(msg));
      }
    },
    [refreshFiles],
  );

  useEffect(() => {
    if (token) void refreshFiles();
  }, [token, refreshFiles]);

  async function doAuth() {
    try {
      const path = mode === "register" ? "/auth/register" : "/auth/login";
      const res = await api.post(path, { email, password });
      const t = res.data?.access_token;
      if (!t) throw new Error("No token returned");
      setToken(t);
      setTok(t);
      setPassword("");
      await refreshFiles();
    } catch (e) {
      const msg = e?.response?.data?.detail || e?.message || "Auth failed";
      window.alert(String(msg));
    }
  }

  function logout() {
    clearToken();
    setTok("");
    setFiles([]);
    setSelectedId(null);
  }

  if (!token) {
    return (
      <div
        className="relative flex min-h-screen items-center justify-center overflow-hidden bg-[#0a0d1a]"
        style={{
          background: "radial-gradient(ellipse at 30% 40%, rgba(99,102,241,0.1) 0%, transparent 60%), #0a0d1a",
        }}
      >
        <div className="bg-blur pointer-events-none absolute inset-0 z-0">
          <div className="mx-auto grid min-h-screen max-w-6xl grid-cols-1 px-4 py-10 lg:grid-cols-2">
            <div className="flex items-center justify-center lg:justify-start">
              <div>
                <div className="text-5xl font-semibold leading-tight text-slate-100 md:text-6xl">AI Document & Media Q&A</div>
                <div className="mt-4 max-w-[320px] text-sm text-slate-300 opacity-50">
                  Upload PDFs, audio, and video, ask contextual questions, summarize content, and jump to precise
                  timestamps.
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="relative z-10 w-full max-w-[420px] px-4">
          <div className="login-card mx-auto w-full text-slate-100">
            <div className="text-center">
              <div className="whitespace-nowrap text-xl font-semibold tracking-tight text-slate-100 sm:text-2xl">AI Document & Media Q&A</div>
              <div className="mt-1 text-sm text-slate-300 opacity-60">
                {mode === "login" ? "Sign in to continue" : "Create account to continue"}
              </div>
            </div>

            <div className="mt-6 space-y-4">
              <div>
                <label className="mb-2 block text-[12px] font-medium uppercase tracking-[0.05em] text-slate-200 opacity-60">
                  Email
                </label>
                <input
                  className="tap-target w-full rounded-[10px] border border-white/10 bg-white/10 px-4 py-3 text-[16px] text-slate-100 outline-none transition-all duration-200 ease-in-out placeholder:text-slate-400 sm:text-[15px]"
                  style={{
                    borderColor: "rgba(255,255,255,0.12)",
                    background: "rgba(255,255,255,0.07)",
                  }}
                  onFocus={(e) => {
                    e.currentTarget.style.borderColor = "rgba(99,102,241,0.6)";
                    e.currentTarget.style.boxShadow = "0 0 0 3px rgba(99,102,241,0.15)";
                  }}
                  onBlur={(e) => {
                    e.currentTarget.style.borderColor = "rgba(255,255,255,0.12)";
                    e.currentTarget.style.boxShadow = "none";
                  }}
                  placeholder="Enter your email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </div>

              <div>
                <label className="mb-2 block text-[12px] font-medium uppercase tracking-[0.05em] text-slate-200 opacity-60">
                  Password
                </label>
                <input
                  className="tap-target w-full rounded-[10px] border border-white/10 bg-white/10 px-4 py-3 text-[16px] text-slate-100 outline-none transition-all duration-200 ease-in-out placeholder:text-slate-400 sm:text-[15px]"
                  style={{
                    borderColor: "rgba(255,255,255,0.12)",
                    background: "rgba(255,255,255,0.07)",
                  }}
                  onFocus={(e) => {
                    e.currentTarget.style.borderColor = "rgba(99,102,241,0.6)";
                    e.currentTarget.style.boxShadow = "0 0 0 3px rgba(99,102,241,0.15)";
                  }}
                  onBlur={(e) => {
                    e.currentTarget.style.borderColor = "rgba(255,255,255,0.12)";
                    e.currentTarget.style.boxShadow = "none";
                  }}
                  placeholder="Enter your password"
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
              </div>

              <button
                type="button"
                onClick={doAuth}
                className="tap-target hover-scale w-full rounded-[10px] border-0 px-4 py-[13px] text-[15px] font-semibold text-white transition-all duration-200 ease-in-out hover:scale-[1.01]"
                style={{
                  minHeight: "48px",
                  background: "linear-gradient(135deg, #6366f1, #8b5cf6)",
                }}
              >
                Continue
              </button>
            </div>

            <div className="my-4 h-px bg-white/10" />

            <div className="text-center text-sm text-slate-300 opacity-85">
              {mode === "login" ? "Don't have an account? " : "Already have an account? "}
              <button
                type="button"
                onClick={() => setMode(mode === "login" ? "register" : "login")}
                className="tap-target inline-flex items-center text-sm text-indigo-300 transition-all duration-200 ease-in-out hover:underline"
              >
                {mode === "login" ? "Register" : "Login"}
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-[#0a0d1a]">
      <div className="mx-auto max-w-6xl px-3 py-4 sm:px-4 sm:py-8">
        <header className="flex flex-col gap-3 border-b border-slate-800 pb-4 sm:pb-6 md:flex-row md:items-end md:justify-between">
          <div>
            <div className="dashboard-title-clamp font-semibold tracking-tight text-slate-100">AI Document & Media Q&A</div>
            <div className="hide-mobile-subtitle mt-1 text-sm text-slate-400">
              Upload a file, ask questions, summarize, and jump to timestamps in audio/video answers.
            </div>
          </div>

          <div className="flex items-center gap-3">
            <div className="text-xs text-slate-400 sm:text-sm">Signed in</div>
            <button type="button" onClick={logout} className="tap-target rounded-lg bg-slate-800 px-2.5 py-1.5 text-xs sm:px-3 sm:py-2 sm:text-sm">
              Logout
            </button>
          </div>
        </header>

        <main className="dashboard-grid mt-5 sm:mt-8">
          <div className="space-y-4 sm:space-y-6">
            <FileUpload
              onUploaded={async () => {
                await refreshFiles();
              }}
            />

            <div className="panel-pad rounded-xl border border-slate-800 bg-slate-900/40">
              <div className="text-sm font-semibold text-slate-200">Your files</div>
              <div className="mt-3 space-y-2">
                {files.length ? (
                  files.map((f) => (
                    <div key={f.id} className="flex flex-wrap items-start gap-2">
                      <label className="tap-target flex min-w-0 flex-1 cursor-pointer items-center gap-2 text-sm">
                        <input
                          type="radio"
                          name="file"
                          checked={selectedId === f.id}
                          onChange={() => setSelectedId(f.id)}
                        />
                        <span className="max-w-[45vw] truncate text-slate-200 sm:max-w-none">{f.original_name}</span>
                        <span className="shrink-0 text-[11px] text-slate-500 sm:text-xs">
                          ({f.kind}) {f.status}
                        </span>
                      </label>
                      <button
                        type="button"
                        className="tap-target shrink-0 rounded-md border border-slate-600 px-2 py-0.5 text-[11px] font-medium text-slate-300 hover:bg-slate-800 sm:text-xs"
                        onClick={(e) => {
                          e.preventDefault();
                          void deleteUpload(f);
                        }}
                      >
                        Delete
                      </button>
                      {f.status === "error" && f.error_message ? (
                        <div className="basis-full ml-6 mt-1 text-xs text-red-300">{f.error_message}</div>
                      ) : null}
                    </div>
                  ))
                ) : (
                  <div className="text-sm text-slate-500">No uploads yet.</div>
                )}
              </div>
            </div>

            <SummaryPanel fileId={selectedId} />

            {selected && (selected.kind === "audio" || selected.kind === "video") ? (
              <div className="panel-pad rounded-xl border border-slate-800 bg-slate-900/40">
                <div className="text-sm font-semibold text-slate-200">Media preview</div>
                <div className="mt-3">
                  <MediaPlayer fileId={selected.id} kind={selected.kind} jumpEvent={jumpEvent} />
                </div>
                {playLabel ? (
                  <button
                    type="button"
                    className="tap-target mt-3 w-full rounded-lg bg-slate-100 px-3 py-2 text-sm font-semibold text-slate-900 sm:w-auto"
                    onClick={() => {
                      if (!playLabel) return;
                      setJumpEvent({ label: playLabel, nonce: Date.now() });
                    }}
                  >
                    ▶ Play from {playLabel}
                  </button>
                ) : (
                  <div className="mt-3 text-xs text-slate-500">
                    Ask a question about the media; if a timestamp is found, a play button will appear.
                  </div>
                )}
              </div>
            ) : null}
          </div>

          <div className="space-y-4 sm:space-y-6">
            <ChatBox
              fileId={selectedId}
              onAnswerMeta={(meta) => {
                const ts = meta?.timestamp || null;
                setPlayLabel(ts);
              }}
            />
          </div>
        </main>
      </div>
    </div>
  );
}
