import { useState } from "react";
import { api, fileUrl, pollJob } from "../services/api";
import type { Job, ProjectSummary, SystemInfo } from "../services/types";
import { ProgressBar } from "./Panels";

interface Props {
  projects: ProjectSummary[];
  system: SystemInfo | null;
  onClose: () => void;
  onDone: () => void;
}

interface BatchItem {
  project_id: string;
  name?: string;
  status: "ok" | "skipped" | "failed";
  zip?: string | null;
  files?: string[];
  error?: string;
  reason?: string;
  limitations?: string[];
}

/** Apply one preset and one export setting to several analyzed projects in a single job. */
export function BatchDialog({ projects, system, onClose, onDone }: Props) {
  const [ids, setIds] = useState<Set<string>>(new Set(projects.filter((p) => p.status === "analyzed").map((p) => p.id)));
  const [preset, setPreset] = useState("remove_music");
  const [format, setFormat] = useState("wav");
  const [loud, setLoud] = useState("none");
  const [stems, setStems] = useState(false);
  const [zip, setZip] = useState(true);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);

  const toggle = (id: string) => setIds((s) => { const n = new Set(s); if (n.has(id)) n.delete(id); else n.add(id); return n; });
  const busy = !!job && ["queued", "running"].includes(job.status);

  const start = async () => {
    setError(null);
    try {
      const items = ["mix", "metadata", "timeline", ...(stems ? ["dialogue", "bgm", "sfx", "music", "noise", "original"] : [])];
      const j = await api.batch({ project_ids: [...ids], preset, export: { items, format, loudness_preset: loud, zip } });
      setJob(j);
      const done = await pollJob(j.id, setJob);
      if (done.status === "succeeded") onDone();
    } catch (e: any) { setError(e.message ?? String(e)); }
  };

  const res = job?.status === "succeeded" ? (job.result as { items: BatchItem[]; ok: number; failed: number; skipped: number }) : null;
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Batch">
        <h2>Batch</h2>
        <p className="muted small">Applies one preset and one export setting to every selected project, one after another. Projects that are not analyzed yet are skipped.</p>
        <div className="export-grid">
          <div>
            <h4>Projects</h4>
            {projects.length === 0 && <p className="muted small">No projects yet.</p>}
            {projects.map((p) => (
              <label key={p.id} className={`opt ${p.status !== "analyzed" ? "disabled" : ""}`}>
                <input type="checkbox" disabled={p.status !== "analyzed" || busy} checked={ids.has(p.id) && p.status === "analyzed"} onChange={() => toggle(p.id)} />{" "}
                {p.name} <span className="muted small">· {p.status}</span>
              </label>
            ))}
          </div>
          <div>
            <h4>Preset</h4>
            <select value={preset} onChange={(e) => setPreset(e.target.value)} disabled={busy}>
              {Object.entries(system?.presets ?? {}).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
            </select>
            <h4>Format</h4>
            <select value={format} onChange={(e) => setFormat(e.target.value)} disabled={busy}>
              <option value="wav">WAV · 48 kHz · 24-bit</option>
              <option value="flac">FLAC · 48 kHz</option>
              <option value="mp3">MP3 · 320 kbps</option>
            </select>
            <h4>Loudness (cleaned mix)</h4>
            <select value={loud} onChange={(e) => setLoud(e.target.value)} disabled={busy}>
              <option value="none">Keep original level</option>
              <option value="youtube">YouTube −14 LUFS / −1 dBTP</option>
              <option value="tiktok">TikTok / Reels / Shorts −14 LUFS</option>
              <option value="podcast">Podcast −16 LUFS</option>
              <option value="broadcast">Broadcast EBU R128 −23 LUFS</option>
            </select>
            <label className="opt"><input type="checkbox" checked={stems} onChange={(e) => setStems(e.target.checked)} disabled={busy} /> Also export all five stems</label>
            <label className="opt"><input type="checkbox" checked={zip} onChange={(e) => setZip(e.target.checked)} disabled={busy} /> ZIP package per project</label>
          </div>
        </div>
        {job && !res && <ProgressBar value={job.progress} label={`${job.message} ${Math.round(job.progress * 100)}%`} />}
        {job?.status === "failed" && <p className="error-text">{job.error}</p>}
        {error && <p className="error-text">{error}</p>}
        {res && (
          <div className="export-results">
            <p className="muted small">{res.ok} exported · {res.skipped} skipped · {res.failed} failed</p>
            <ul>
              {res.items.map((it) => (
                <li key={it.project_id}>
                  {it.name ?? it.project_id} —{" "}
                  {it.status === "ok" && it.zip && <a href={fileUrl(it.project_id, it.zip, true)}>Download ZIP</a>}
                  {it.status === "ok" && !it.zip && <span className="muted small">{it.files?.length ?? 0} files</span>}
                  {it.status === "skipped" && <span className="muted small">skipped: {it.reason}</span>}
                  {it.status === "failed" && <span className="error-text">failed: {it.error}</span>}
                </li>
              ))}
            </ul>
          </div>
        )}
        <div className="row gap end">
          <button className="btn ghost" onClick={onClose}>Close</button>
          <button className="btn primary" disabled={busy || ids.size === 0} onClick={start}>Run batch</button>
        </div>
      </div>
    </div>
  );
}
