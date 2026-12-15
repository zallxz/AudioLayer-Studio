"""Application service: the single façade used by both the REST API and the MCP server.

Every public method takes an ``owner`` (authenticated principal). In local single-user
mode the owner is ``"local"``; with ``AUDIOLAYER_AUTH_TOKENS`` set, each token maps to a
principal and projects/jobs are only visible to their owner.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from ..config import Settings
from ..export.exporter import export_project
from ..separation.mixer import render_mix
from ..workers.jobs import JobContext, JobManager
from . import pipeline
from .components import Components, build_components, system_info
from .errors import Conflict, Forbidden, NotFound
from .paths import validate_input_path
from .schemas import (
    CATEGORIES,
    CATEGORY_DEFAULT_STREAM,
    CATEGORY_DEFINITIONS,
    AnalyzeOptions,
    Category,
    ExportOptions,
    Job,
    Project,
    Segment,
    new_id,
)
from .store import ProjectStore

PRESETS: dict[str, dict[str, Any]] = {
    "remove_music": {"remove": ["bgm", "music"], "label": "Remove all music (BGM + foreground)",
                     "why": "Generator added music you did not ask for."},
    "dialogue_only": {"remove": ["bgm", "music", "sfx", "noise"], "label": "Dialogue only",
                      "why": "Clean voice track for re-scoring or captions."},
    "music_and_effects": {"remove": ["dialogue"], "label": "Music & Effects (M&E)",
                          "why": "Replace the AI voice / dub into another language while keeping the soundscape."},
    "remove_noise": {"remove": ["noise"], "label": "Remove noise", "why": "Hiss, hum, rumble, DC."},
    "remove_sfx": {"remove": ["sfx"], "label": "Remove sound effects", "why": "Random or wrong SFX."},
    "remove_gibberish": {"remove": [], "mute_flag": "unintelligible", "label": "Mute gibberish dialogue",
                         "why": "Mute only dialogue segments the recogniser flags as unintelligible."},
    "clear": {"remove": [], "label": "Original (nothing removed)", "why": "Reset the selection."},
}
HISTORY_LIMIT = 50
MIN_SEGMENT_S = 0.05  # shortest segment a user may draw or split off


def _retitle(seg: Segment, category: str) -> None:
    """Keep a music segment's description in step with its BGM/Music role."""
    if category not in ("bgm", "music"):
        return
    old, new = ("Background music", "Foreground music") if category == "music" else ("Foreground music", "Background music")
    if seg.description.startswith(old):
        seg.description = new + seg.description[len(old):]


class _SliceContext:
    """Maps a sub-job's stage progress into a slice of the batch job's progress."""

    def __init__(self, ctx: JobContext, lo: float, hi: float):
        self._ctx, self._lo, self._hi = ctx, lo, hi

    def check_cancel(self) -> None:
        self._ctx.check_cancel()

    def stage(self, name: str, lo: float, hi: float, message: str = "") -> None:
        w = self._hi - self._lo
        self._ctx.stage(name, self._lo + w * lo, self._lo + w * hi, message)

    def progress(self, frac: float, *, force: bool = False) -> None:
        self._ctx.progress(frac, force=force)

    def sub(self, lo: float, hi: float) -> Any:
        return self._ctx.sub(lo, hi)


class AudioLayerService:
    def __init__(self, settings: Settings, components: Components | None = None):
        self.settings = settings
        settings.ensure_dirs()
        self.store = ProjectStore(settings)
        self.components = components or build_components(settings)
        self.jobs = JobManager(self.store, settings.workers)

    # ---- system ---------------------------------------------------------------
    def system(self) -> dict[str, Any]:
        info = system_info(self.settings, self.components)
        info["categories"] = CATEGORY_DEFINITIONS
        info["presets"] = {k: {"label": v["label"], "why": v["why"], "remove": v["remove"]} for k, v in PRESETS.items()}
        return info

    # ---- projects -------------------------------------------------------------
    def create_from_file(self, path: Path, filename: str, owner: str, *, move: bool = True) -> Project:
        return pipeline.ingest(self.store, self.settings, path, name=filename, owner=owner, move=move)

    def create_from_local_path(self, raw: str, owner: str) -> Project:
        roots = list(self.settings.input_dirs)
        p = validate_input_path(raw, roots)
        return pipeline.ingest(self.store, self.settings, p, owner=owner, move=False)

    def list_projects(self, owner: str) -> list[Project]:
        return self.store.list(owner=owner)

    def get(self, project_id: str, owner: str) -> Project:
        return self.store.load(project_id, owner=owner)

    def delete(self, project_id: str, owner: str) -> None:
        if self.jobs.active_for(project_id):
            raise Conflict("Project has running jobs; cancel them first")
        self.store.delete(project_id, owner=owner)

    # ---- jobs -----------------------------------------------------------------
    def _busy(self, project_id: str, kinds: tuple[str, ...] = ("analyze",)) -> None:
        for j in self.jobs.active_for(project_id):
            if j.kind in kinds:
                raise Conflict(f"A {j.kind} job is already running for this project", hint=f"job_id={j.id}")

    def analyze(self, project_id: str, opts: AnalyzeOptions, owner: str) -> Job:
        self.get(project_id, owner)
        self._busy(project_id, ("analyze", "render_stems", "export"))
        with self.store.edit(project_id) as pr:
            pr.status = "analyzing"
            pr.error = None

        def run(ctx: JobContext) -> dict[str, Any]:
            return pipeline.analyze(self.store, self.settings, self.components, project_id, opts, ctx)

        def done(job: Job) -> None:
            if job.status != "succeeded":
                with self.store.edit(project_id) as pr:
                    pr.status = "error" if job.status == "failed" else ("analyzed" if pr.analysis else "uploaded")
                    pr.error = job.error

        return self.jobs.submit(project_id, "analyze", run, owner=owner, on_done=done)

    def job(self, job_id: str, owner: str) -> Job:
        job = self.jobs.get(job_id)
        if job.owner != owner:
            raise NotFound(f"Job {job_id} not found")
        return job

    def cancel(self, job_id: str, owner: str) -> Job:
        self.job(job_id, owner)
        return self.jobs.cancel(job_id)

    # ---- segments & mix state ------------------------------------------------------
    def _snapshot(self, pr: Project) -> None:
        pr.history.append({"segments": [s.model_dump() for s in pr.segments], "removed": list(pr.mix.removed)})
        del pr.history[:-HISTORY_LIMIT]
        pr.redo.clear()

    def segments(self, project_id: str, owner: str, category: str | None = None) -> list[Segment]:
        pr = self.get(project_id, owner)
        segs = pr.segments
        if category:
            if category not in CATEGORIES:
                raise NotFound(f"Unknown category {category!r}")
            segs = [s for s in segs if s.category == category]
        return segs

    def update_segment(self, project_id: str, segment_id: str, owner: str, *, category: Category | None = None,
                       muted: bool | None = None, solo: bool | None = None, start: float | None = None,
                       end: float | None = None) -> dict[str, Any]:
        self.get(project_id, owner)
        rerender = False
        with self.store.edit(project_id) as pr:
            seg = next((s for s in pr.segments if s.id == segment_id), None)
            if seg is None:
                raise NotFound(f"Segment {segment_id} not found")
            self._snapshot(pr)
            dur = pr.media.audio_duration or 1e9
            if category is not None and category != seg.category:
                if category not in CATEGORIES:
                    raise NotFound(f"Unknown category {category!r}")
                _retitle(seg, category)
                seg.category = category
                seg.edited = True
                seg.uncertain = False
                if "role_uncertain" in seg.flags:
                    seg.flags.remove("role_uncertain")
                rerender = True
            if start is not None or end is not None:
                ns = seg.start if start is None else max(0.0, float(start))
                ne = seg.end if end is None else min(dur, float(end))
                if ne <= ns:
                    raise Conflict("Segment end must be after start")
                seg.start, seg.end, seg.edited = round(ns, 3), round(ne, 3), True
                rerender = True
            if muted is not None:
                seg.muted = bool(muted)
            if solo is not None:
                seg.solo = bool(solo)
            separated = bool(pr.analysis and pr.analysis.separated)
            result = seg.model_dump()
        job = self._rerender(project_id, owner) if (rerender and separated) else None
        return {"segment": result, "render_job": job.model_dump() if job else None,
                "note": None if separated or not rerender else
                "Label saved. This analysis has no separation, so the change affects reports only."}

    # ---- manual segment editing ----------------------------------------------------
    def _bounds(self, pr: Project, start: float, end: float) -> tuple[float, float]:
        """Clamp a time range to the media and reject anything shorter than MIN_SEGMENT_S."""
        dur = pr.media.audio_duration or 0.0
        s, e = float(start), float(end)
        if e < s:
            s, e = e, s
        if dur > 0:
            s, e = max(0.0, s), min(dur, e)
        if e - s < MIN_SEGMENT_S:
            raise Conflict(f"A segment must be at least {MIN_SEGMENT_S:g} s long",
                           hint=f"Got {s:.3f}-{e:.3f} s" + (f" (media is {dur:.3f} s)" if dur else ""))
        return round(s, 3), round(e, 3)

    def _segments_result(self, pr: Project, segment: Segment | None, separated: bool, rerender: bool,
                         owner: str, project_id: str) -> dict[str, Any]:
        job = self._rerender(project_id, owner) if (rerender and separated) else None
        return {"segment": segment.model_dump() if segment else None,
                "segments": [s.model_dump() for s in pr.segments],
                "render_job": job.model_dump() if job else None,
                "note": None if separated or not rerender else
                "Edit saved. This analysis has no separation, so the change affects reports only."}

    def create_segment(self, project_id: str, owner: str, *, category: Category, start: float, end: float,
                       description: str = "") -> dict[str, Any]:
        """Add a segment by hand. It routes its category's stream inside the range and wins over
        detected segments where they overlap."""
        if category not in CATEGORIES:
            raise NotFound(f"Unknown category {category!r}")
        self.get(project_id, owner)
        with self.store.edit(project_id) as pr:
            s, e = self._bounds(pr, start, end)
            separated = bool(pr.analysis and pr.analysis.separated)
            seg = Segment(category=category, start=s, end=e, confidence=1.0,
                          stream=CATEGORY_DEFAULT_STREAM[category] if separated else "mix",
                          description=description.strip() or "Added manually",
                          flags=[] if separated else ["not_removable"], edited=True, manual=True)
            self._snapshot(pr)
            pr.segments.append(seg)
            pr.segments.sort(key=lambda x: (x.start, x.category))
            result = self._segments_result(pr, seg, separated, True, owner, project_id)
        return result

    def split_segment(self, project_id: str, segment_id: str, owner: str, at: float) -> dict[str, Any]:
        """Cut a segment in two at ``at`` seconds (must lie inside the segment)."""
        self.get(project_id, owner)
        with self.store.edit(project_id) as pr:
            seg = next((s for s in pr.segments if s.id == segment_id), None)
            if seg is None:
                raise NotFound(f"Segment {segment_id} not found")
            cut = round(float(at), 3)
            if cut - seg.start < MIN_SEGMENT_S or seg.end - cut < MIN_SEGMENT_S:
                raise Conflict(f"Split point must be at least {MIN_SEGMENT_S:g} s inside the segment",
                               hint=f"Segment is {seg.start:.3f}-{seg.end:.3f} s, split at {cut:.3f} s")
            self._snapshot(pr)
            tail = seg.model_copy(deep=True)
            tail.id = new_id("seg")
            tail.start, tail.edited = cut, True
            seg.end, seg.edited = cut, True
            pr.segments.append(tail)
            pr.segments.sort(key=lambda x: (x.start, x.category))
            separated = bool(pr.analysis and pr.analysis.separated)
            result = self._segments_result(pr, tail, separated, True, owner, project_id)
        return result

    def merge_segments(self, project_id: str, owner: str, segment_ids: Sequence[str]) -> dict[str, Any]:
        """Merge two or more segments of the same category and stream into one spanning them all."""
        ids = list(dict.fromkeys(segment_ids))
        if len(ids) < 2:
            raise Conflict("Give at least two segment ids to merge")
        self.get(project_id, owner)
        with self.store.edit(project_id) as pr:
            found = [s for s in pr.segments if s.id in ids]
            missing = [i for i in ids if i not in {s.id for s in found}]
            if missing:
                raise NotFound(f"Segment(s) not found: {missing}")
            if len({s.category for s in found}) > 1:
                raise Conflict("Segments must share a category to merge")
            if len({s.stream for s in found}) > 1:
                raise Conflict("Segments must come from the same stream to merge")
            keep = found[0]
            self._snapshot(pr)
            transcripts = [s.transcript for s in found if s.transcript]
            keep.start = round(min(s.start for s in found), 3)
            keep.end = round(max(s.end for s in found), 3)
            keep.edited = True
            keep.manual = any(s.manual for s in found)
            keep.flags = list(dict.fromkeys(f for s in found for f in s.flags))
            if len(set(transcripts)) > 1:
                keep.transcript = None  # do not invent a transcript for a span that covers several utterances
            if "merged" not in keep.flags:
                keep.flags.append("merged")
            pr.segments = [s for s in pr.segments if s.id not in {x.id for x in found[1:]}]
            pr.segments.sort(key=lambda x: (x.start, x.category))
            separated = bool(pr.analysis and pr.analysis.separated)
            result = self._segments_result(pr, keep, separated, True, owner, project_id)
        return result

    def delete_segment(self, project_id: str, segment_id: str, owner: str) -> dict[str, Any]:
        """Remove a segment. Its audio returns to the stream's default category."""
        self.get(project_id, owner)
        with self.store.edit(project_id) as pr:
            seg = next((s for s in pr.segments if s.id == segment_id), None)
            if seg is None:
                raise NotFound(f"Segment {segment_id} not found")
            self._snapshot(pr)
            pr.segments = [s for s in pr.segments if s.id != segment_id]
            separated = bool(pr.analysis and pr.analysis.separated)
            result = self._segments_result(pr, None, separated, True, owner, project_id)
            result["deleted"] = segment_id
        return result

    def _rerender(self, project_id: str, owner: str) -> Job:
        def run(ctx: JobContext) -> dict[str, Any]:
            ctx.stage("render", 0, 1, "Re-rendering category stems")
            return {"stems_version": pipeline.render_preview_stems(self.store, project_id)}

        return self.jobs.submit(project_id, "render_stems", run, owner=owner)

    def set_removed(self, project_id: str, categories: Sequence[str], owner: str) -> Project:
        bad = [c for c in categories if c not in CATEGORIES]
        if bad:
            raise NotFound(f"Unknown categories: {bad}")
        self.get(project_id, owner)
        with self.store.edit(project_id) as pr:
            self._snapshot(pr)
            pr.mix.removed = [c for c in CATEGORIES if c in categories]  # type: ignore[misc]
            return pr

    def apply_preset(self, project_id: str, preset: str, owner: str) -> Project:
        if preset not in PRESETS:
            raise NotFound(f"Unknown preset {preset!r}", hint="Presets: " + ", ".join(PRESETS))
        self.get(project_id, owner)
        p = PRESETS[preset]
        with self.store.edit(project_id) as pr:
            self._snapshot(pr)
            pr.mix.removed = list(p["remove"])
            flag = p.get("mute_flag")
            for s in pr.segments:
                s.solo = False
                if flag:
                    s.muted = flag in s.flags
                elif preset == "clear":
                    s.muted = False
            return pr

    def undo(self, project_id: str, owner: str, *, redo: bool = False) -> Project:
        self.get(project_id, owner)
        with self.store.edit(project_id) as pr:
            src, dst = (pr.redo, pr.history) if redo else (pr.history, pr.redo)
            if not src:
                raise Conflict("Nothing to " + ("redo" if redo else "undo"))
            state = src.pop()
            dst.append({"segments": [s.model_dump() for s in pr.segments], "removed": list(pr.mix.removed)})
            labels_before = [(s.id, s.category, s.start, s.end) for s in pr.segments]
            pr.segments = [Segment.model_validate(s) for s in state["segments"]]
            pr.mix.removed = state["removed"]
            changed = labels_before != [(s.id, s.category, s.start, s.end) for s in pr.segments]
            separated = bool(pr.analysis and pr.analysis.separated)
        if changed and separated:
            self._rerender(project_id, owner)
        return self.get(project_id, owner)

    def reset_edits(self, project_id: str, owner: str) -> Project:
        """Back to the detected state: labels, mutes, solos and hand-drawn segments are dropped."""
        self.get(project_id, owner)
        with self.store.edit(project_id) as pr:
            self._snapshot(pr)
            pr.segments = [s for s in pr.segments if not s.manual]
            for s in pr.segments:
                if s.original_category:
                    _retitle(s, s.original_category)
                    s.category = s.original_category
                s.muted = s.solo = s.edited = False
            pr.mix.removed = []
            separated = bool(pr.analysis and pr.analysis.separated)
        if separated:
            self._rerender(project_id, owner)
        return self.get(project_id, owner)

    # ---- rendering & export ----------------------------------------------------------
    def limitations_for(self, pr: Project, removed: Sequence[str]) -> list[str]:
        out: list[str] = []
        if not pr.analysis:
            return ["Project has not been analyzed yet."]
        if not pr.analysis.separated:
            out.append("No separation for this analysis: removal cannot change the audio. Re-run analysis with "
                       "separation enabled.")
            return out
        if "sfx" in removed or "bgm" in removed or "music" in removed:
            n = sum("overlaps_music_split_estimated" in s.flags for s in pr.segments)
            if n:
                out.append(f"{n} SFX segment(s) overlap music; the music/SFX split there is estimated.")
        if "bgm" in removed and "music" not in removed or "music" in removed and "bgm" not in removed:
            n = sum("role_uncertain" in s.flags for s in pr.segments if s.category in ("bgm", "music"))
            if n:
                out.append(f"{n} music segment(s) have an uncertain BGM/Music role — check them in the timeline.")
        if "noise" in removed:
            if not any(s.category == "noise" and s.stream == "noise" for s in pr.segments):
                out.append("No removable noise was detected; the noise stem is (near) silent.")
            if any("clipping" in s.flags for s in pr.segments):
                out.append("Clipping cannot be removed by separation.")
        if "dialogue" in removed:
            out.append("Removing dialogue can leave faint vocal artifacts in music/effects; check sung parts.")
        return out

    def render_preview(self, project_id: str, owner: str, remove: Sequence[str] | None = None) -> Job:
        pr = self.get(project_id, owner)
        streams = pipeline.stream_paths(self.store, project_id)
        if not streams:
            raise Conflict("No separated streams for this project", hint="Run analyze_media with separate=true")
        removed = list(pr.mix.removed if remove is None else remove)
        key = hashlib.sha256(json.dumps({
            "r": sorted(removed), "s": [(s.id, s.category, s.start, s.end, s.muted, s.solo) for s in pr.segments],
        }).encode()).hexdigest()[:12]

        def run(ctx: JobContext) -> dict[str, Any]:
            ctx.stage("render", 0, 1, "Rendering preview mix")
            dst = self.store.path(project_id, "renders", f"preview_{key}.wav")
            if not dst.exists():
                tmp = dst.with_suffix(".tmp.wav")
                render_mix(streams, pr.segments, removed, tmp, check_cancel=ctx.check_cancel)
                tmp.replace(dst)
            return {"file": f"renders/{dst.name}", "removed": removed,
                    "limitations": self.limitations_for(pr, removed)}

        return self.jobs.submit(project_id, "render_preview", run, owner=owner)

    def export(self, project_id: str, opts: ExportOptions, owner: str) -> Job:
        pr = self.get(project_id, owner)
        self._busy(project_id, ("analyze",))
        removed = list(opts.remove if opts.remove is not None else pr.mix.removed)

        def run(ctx: JobContext) -> dict[str, Any]:
            res = export_project(self.store, project_id, opts, ctx)
            res["limitations"] = self.limitations_for(self.store.load(project_id), removed)
            guard = res.get("info", {}).get("loudness_guard") or {}
            if guard.get("reason"):
                res["limitations"].append(guard["reason"])
            return res

        return self.jobs.submit(project_id, "export", run, owner=owner)

    # ---- batch -----------------------------------------------------------------------
    def batch(self, project_ids: Sequence[str], owner: str, *, preset: str | None = None,
              remove: Sequence[str] | None = None, opts: ExportOptions | None = None) -> Job:
        """Apply the same selection and export to several projects, one after another, in one job.

        Projects that are not analyzed are skipped and a failing project does not stop the rest.
        """
        ids = list(dict.fromkeys(project_ids))
        if not ids:
            raise Conflict("No projects given")
        for pid in ids:
            self.get(pid, owner)
            self._busy(pid, ("analyze", "export", "batch"))
        if preset and preset not in PRESETS:
            raise NotFound(f"Unknown preset {preset!r}", hint="Presets: " + ", ".join(PRESETS))
        if remove is not None:
            bad = [c for c in remove if c not in CATEGORIES]
            if bad:
                raise NotFound(f"Unknown categories: {bad}")
        ex = opts or ExportOptions()
        n = len(ids)

        def run(ctx: JobContext) -> dict[str, Any]:
            items: list[dict[str, Any]] = []
            for i, pid in enumerate(ids):
                ctx.check_cancel()
                ctx.stage(f"batch:{i + 1}/{n}", i / n, (i + 1) / n, f"Processing {i + 1}/{n}")
                entry: dict[str, Any] = {"project_id": pid}
                try:
                    pr = self.get(pid, owner)
                    entry["name"] = pr.name
                    if pr.status != "analyzed":
                        entry.update(status="skipped", reason=f"Project status is {pr.status}; analyze it first.")
                    else:
                        if preset:
                            self.apply_preset(pid, preset, owner)
                        if remove is not None:
                            self.set_removed(pid, list(remove), owner)
                        pr = self.get(pid, owner)
                        sub = cast(JobContext, _SliceContext(ctx, i / n, (i + 1) / n))
                        res = export_project(self.store, pid, ex, sub)
                        entry.update(status="ok", removed=list(pr.mix.removed), files=res["files"], dir=res["dir"],
                                     zip=res.get("zip"), skipped=res.get("skipped", []),
                                     limitations=self.limitations_for(pr, list(pr.mix.removed)))
                except Exception as e:  # noqa: BLE001 - one bad project must not stop the batch
                    entry.update(status="failed", error=getattr(e, "message", None) or f"{type(e).__name__}: {e}")
                items.append(entry)
            count = {k: sum(1 for x in items if x["status"] == k) for k in ("ok", "failed", "skipped")}
            return {"items": items, **count}

        return self.jobs.submit(ids[0], "batch", run, owner=owner)

    def resolve_file(self, project_id: str, rel: str, owner: str) -> Path:
        self.get(project_id, owner)
        allowed = ("exports/", "renders/", "stems/", "audio/master.wav", "original/")
        if not any(rel == a or rel.startswith(a) for a in allowed):
            raise Forbidden("File is not downloadable")
        p = self.store.path(project_id, rel)
        if not p.is_file():
            raise NotFound(f"File not found: {rel}")
        return p

    def quality_report(self, project_id: str, owner: str) -> dict[str, Any]:
        pr = self.get(project_id, owner)
        if not pr.analysis:
            raise Conflict("Project has not been analyzed yet")
        a = pr.analysis
        return {"loudness": a.loudness.model_dump(), "issues": [i.model_dump() for i in a.issues],
                "limitations": a.limitations, "category_presence": a.category_presence,
                "presets": {k: v["label"] for k, v in PRESETS.items()}}
