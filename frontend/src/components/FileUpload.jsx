/**
 * FileUpload.jsx — drag-and-drop uploads with a visible progress bar.
 *
 * What: posts multipart files to POST /upload using Axios.
 * Why: the assignment requires PDF/MP3/MP4/WAV uploads with progress feedback.
 */
import { useCallback, useMemo, useState } from "react";
import { useDropzone } from "react-dropzone";
import { api } from "../api.js";

export default function FileUpload({ onUploaded }) {
  const [progress, setProgress] = useState(0);
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState("");
  const [error, setError] = useState("");

  const onDrop = useCallback(
    async (acceptedFiles) => {
      setError("");
      if (!acceptedFiles?.length) return;

      const file = acceptedFiles[0];
      setName(file.name);
      setBusy(true);
      setProgress(0);

      const form = new FormData();
      form.append("file", file);

      try {
        await api.post("/upload", form, {
          headers: { "Content-Type": "multipart/form-data" },
          onUploadProgress: (evt) => {
            try {
              if (!evt.total) return;
              const pct = Math.round((evt.loaded * 100) / evt.total);
              setProgress(pct);
            } catch {
              // If the browser doesn't provide totals, ignore progress math.
            }
          },
        });
        if (onUploaded) onUploaded();
      } catch (e) {
        const msg = e?.response?.data?.detail || e?.message || "Upload failed";
        setError(String(msg));
      } finally {
        setBusy(false);
      }
    },
    [onUploaded],
  );

  const dz = useDropzone({
    onDrop,
    disabled: busy,
    multiple: false,
  });

  const help = useMemo(
    () => "Drag & drop a PDF, MP3, WAV, or MP4 here (or click to pick a file).",
    [],
  );

  return (
    <div className="panel-pad rounded-xl border border-slate-800 bg-slate-900/40">
      <div
        {...dz.getRootProps()}
        className={`tap-target min-h-[100px] cursor-pointer rounded-lg border border-dashed border-slate-700 p-4 text-center sm:p-6 ${
          dz.isDragActive ? "bg-slate-800" : "bg-slate-950/40"
        }`}
      >
        <input {...dz.getInputProps()} />
        <div className="text-sm text-slate-200">{help}</div>
        {name ? <div className="mt-2 text-xs text-slate-400">Selected: {name}</div> : null}
      </div>

      {busy ? (
        <div className="mt-3">
          <div className="text-xs text-slate-400">Upload progress</div>
          <div className="mt-1 h-2 w-full overflow-hidden rounded bg-slate-800">
            <div className="h-2 bg-indigo-500" style={{ width: `${progress}%` }} />
          </div>
          <div className="mt-1 text-xs text-slate-500">{progress}%</div>
        </div>
      ) : null}

      {error ? <div className="mt-3 text-sm text-red-300">{error}</div> : null}
    </div>
  );
}
