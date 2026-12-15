"""Metadata exports: JSON, CSV segment report, SRT transcript, Audacity / DAW marker labels."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from ..core.schemas import CATEGORY_DEFINITIONS, Project


def fmt_ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def srt_ts(t: float) -> str:
    return fmt_ts(t).replace(".", ",")


def metadata_json(project: Project, export_info: dict[str, Any]) -> str:
    data = {
        "schema": "audiolayer.metadata/v1",
        "project": {"id": project.id, "name": project.name, "created_at": project.created_at},
        "media": project.media.model_dump(),
        "category_definitions": CATEGORY_DEFINITIONS,
        "analysis": project.analysis.model_dump() if project.analysis else None,
        "mix": {"removed_categories": project.mix.removed},
        "segments": [s.model_dump() for s in project.segments],
        "export": export_info,
        "timebase": "seconds from the start of the extracted audio (aligned to video start; "
        f"audio_start_offset={project.media.audio_start_offset}s)",
    }
    return json.dumps(data, indent=2)


def segments_csv(project: Project) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "category", "start", "end", "duration", "start_tc", "end_tc", "confidence", "uncertain",
                "stream", "description", "flags", "muted", "edited", "original_category", "intelligibility",
                "transcript"])
    for s in project.segments:
        w.writerow([s.id, s.category, f"{s.start:.3f}", f"{s.end:.3f}", f"{s.duration:.3f}", fmt_ts(s.start),
                    fmt_ts(s.end), f"{s.confidence:.3f}", s.uncertain, s.stream, s.description,
                    ";".join(s.flags), s.muted, s.edited, s.original_category or "",
                    "" if s.intelligibility is None else f"{s.intelligibility:.3f}", s.transcript or ""])
    return buf.getvalue()


def dialogue_srt(project: Project) -> str:
    lines: list[str] = []
    i = 0
    for s in sorted(project.segments, key=lambda x: x.start):
        if s.category != "dialogue" or not s.transcript:
            continue
        i += 1
        text = s.transcript
        if "unintelligible" in s.flags:
            text = f"[unintelligible] {text}"
        lines += [str(i), f"{srt_ts(s.start)} --> {srt_ts(s.end)}", text, ""]
    return "\n".join(lines)


def audacity_labels(project: Project) -> str:
    """Tab-separated label track (File → Import → Labels in Audacity; also readable by many DAWs)."""
    rows = []
    for s in sorted(project.segments, key=lambda x: x.start):
        label = f"{s.category.upper()} {s.confidence:.2f} {s.description}".strip()
        rows.append(f"{s.start:.6f}\t{s.end:.6f}\t{label}")
    return "\n".join(rows) + "\n"


def readme(project: Project, files: list[str], info: dict[str, Any]) -> str:
    removed = ", ".join(info.get("removed") or []) or "nothing"
    lims = project.analysis.limitations if project.analysis else []
    lines = [
        f"AudioLayer Studio export — {project.name}",
        "",
        "All audio files start at t=0 of the source video and have identical length, so they line up",
        "sample-accurately when dropped at the start of a timeline (silence is preserved).",
        f"Format: {info.get('format')} 48 kHz. Cleaned mix removes: {removed}.",
        f"Loudness preset: {info.get('loudness_preset')}.",
        "",
        "Stems sum back to the original (before any loudness normalisation). Noise stem = what the",
        "denoiser removed. Segment-level mutes apply to the cleaned mix only.",
        "",
        "Files:",
        *[f"  - {f}" for f in files],
        *timeline_notes(files),
        "",
        "Limitations reported by the analysis:",
        *([f"  - {x}" for x in lims] or ["  - none"]),
        "",
    ]
    return "\n".join(lines)


# ---- editor timelines: FCPXML, OpenTimelineIO, CMX3600 EDL --------------------------------
MARKER_COLORS: dict[str, str] = {"dialogue": "GREEN", "bgm": "PURPLE", "sfx": "ORANGE", "music": "MAGENTA", "noise": "RED"}
EDL_REELS: dict[str, str] = {"dialogue": "DLG", "bgm": "BGM", "sfx": "SFX", "music": "MUS", "noise": "NSE"}


def _fps(project: Project) -> float:
    fps = project.media.fps or 0.0
    return float(fps) if fps and fps > 0 else 25.0


def _rational(t: float) -> str:
    """FCPXML time: a rational number of seconds (millisecond resolution)."""
    return f"{round(t * 1000)}/1000s"


def _seg_label(s: Any) -> str:
    parts = [s.category.upper(), f"{s.confidence:.2f}"]
    if s.manual:
        parts.append("manual")
    elif s.uncertain:
        parts.append("uncertain")
    return " ".join(parts)


def _seg_note(s: Any) -> str:
    bits = [s.description or "", f"[{s.stream}]"]
    if s.transcript:
        bits.append(f'"{s.transcript}"')
    if s.muted:
        bits.append("(muted)")
    if s.flags:
        bits.append("flags: " + ", ".join(s.flags))
    return " ".join(b for b in bits if b).strip()


def union_intervals(segments: list[Any]) -> list[tuple[float, float]]:
    """Merge overlapping [start, end] ranges, so a cut list never has two events at the same time."""
    out: list[tuple[float, float]] = []
    for a, b in sorted((s.start, s.end) for s in segments):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _tc(t: float, fps: float) -> str:
    """Non-drop timecode HH:MM:SS:FF."""
    nfps = max(1, round(fps))
    frames = int(round(t * fps))
    ff, total = frames % nfps, frames // nfps
    return f"{total // 3600:02d}:{(total // 60) % 60:02d}:{total % 60:02d}:{ff:02d}"


def fcpxml(project: Project, mix_ref: str) -> str:
    """Final Cut Pro X timeline: one clip of the cleaned mix with a marker per segment.

    The media is referenced by file name next to the .fcpxml; Final Cut may ask to relink it.
    """
    from xml.sax.saxutils import quoteattr

    dur = project.media.audio_duration or 0.0
    fps = _fps(project)
    frame_dur = f"1000/{round(fps * 1000)}s"
    q = quoteattr
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<!DOCTYPE fcpxml>",
        '<fcpxml version="1.9">',
        "  <resources>",
        f'    <format id="r1" name="FFAudioFormatRate48000" frameDuration="{frame_dur}"/>',
        f'    <asset id="a1" name={q(mix_ref)} start="0s" duration="{_rational(dur)}" hasAudio="1" '
        'audioRate="48000" audioChannels="2" format="r1">',
        f'      <media-rep kind="original-media" src={q(mix_ref)}/>',
        "    </asset>",
        "  </resources>",
        "  <library>",
        f"    <event name={q(project.name)}>",
        f"      <project name={q(project.name)}>",
        f'        <sequence format="r1" duration="{_rational(dur)}" tcStart="0s" tcFormat="NDF" '
        'audioLayout="stereo" audioRate="48k">',
        "          <spine>",
        f'            <asset-clip ref="a1" name={q(mix_ref)} offset="0s" start="0s" duration="{_rational(dur)}" audioRole="dialogue">',
    ]
    for s in sorted(project.segments, key=lambda x: (x.start, x.category)):
        lines.append(f'              <marker start="{_rational(s.start)}" duration="{_rational(max(s.duration, 0.001))}" '
                     f"value={q(_seg_label(s))} note={q(_seg_note(s))}/>")
    lines += [
        "            </asset-clip>",
        "          </spine>",
        "        </sequence>",
        "      </project>",
        "    </event>",
        "  </library>",
        "</fcpxml>",
        "",
    ]
    return "\n".join(lines)


def _rt(value: float, rate: float) -> dict[str, Any]:
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": rate, "value": round(value * rate)}


def _tr(start: float, end: float, rate: float) -> dict[str, Any]:
    return {"OTIO_SCHEMA": "TimeRange.1", "start_time": _rt(start, rate), "duration": _rt(max(end - start, 0.0), rate)}


def otio(project: Project, mix_ref: str) -> str:
    """OpenTimelineIO (.otio) timeline: the cleaned mix as one audio clip with a marker per segment.

    Readable by DaVinci Resolve, Hiero, otioview and anything else built on OpenTimelineIO.
    """
    dur = project.media.audio_duration or 0.0
    rate = float(project.media.working_sample_rate or 48000)
    markers = [{
        "OTIO_SCHEMA": "Marker.2",
        "metadata": {"audiolayer": {"category": s.category, "confidence": s.confidence, "stream": s.stream,
                                    "flags": s.flags, "manual": s.manual, "muted": s.muted}},
        "name": _seg_label(s),
        "color": MARKER_COLORS.get(s.category, "WHITE"),
        "marked_range": _tr(s.start, s.end, rate),
        "comment": _seg_note(s),
    } for s in sorted(project.segments, key=lambda x: (x.start, x.category))]
    clip = {
        "OTIO_SCHEMA": "Clip.2",
        "metadata": {},
        "name": mix_ref,
        "source_range": _tr(0.0, dur, rate),
        "effects": [],
        "markers": markers,
        "enabled": True,
        "media_references": {
            "DEFAULT_MEDIA": {
                "OTIO_SCHEMA": "ExternalReference.1",
                "metadata": {},
                "name": mix_ref,
                "available_range": _tr(0.0, dur, rate),
                "available_image_bounds": None,
                "target_url": mix_ref,
            }
        },
        "active_media_reference_key": "DEFAULT_MEDIA",
    }
    track: dict[str, Any] = {
        "OTIO_SCHEMA": "Track.1", "metadata": {}, "name": "Cleaned mix", "source_range": None,
        "effects": [], "markers": [], "enabled": True, "kind": "Audio", "children": [clip],
    }
    timeline = {
        "OTIO_SCHEMA": "Timeline.1",
        "metadata": {"audiolayer": {"project_id": project.id, "removed_categories": project.mix.removed}},
        "name": project.name,
        "global_start_time": _rt(0.0, rate),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1", "metadata": {}, "name": "tracks", "source_range": None,
            "effects": [], "markers": [], "enabled": True, "children": [track],
        },
    }
    return json.dumps(timeline, indent=2) + "\n"


def edl(project: Project, category: str, stem_ref: str) -> str:
    """CMX3600 EDL cut list for one category stem (overlapping segments are merged into one event)."""
    fps = _fps(project)
    reel = EDL_REELS.get(category, "STEM")
    lines = [f"TITLE: {project.name} ({category})", "FCM: NON-DROP FRAME", ""]
    for i, (a, b) in enumerate(union_intervals([s for s in project.segments if s.category == category]), 1):
        lines.append(f"{i:03d}  {reel:<8} AA    C        {_tc(a, fps)} {_tc(b, fps)} {_tc(a, fps)} {_tc(b, fps)}")
        lines.append(f"* FROM CLIP NAME: {stem_ref}")
        lines.append("")
    return "\n".join(lines)


def timeline_notes(files: list[str]) -> list[str]:
    if not any(f.endswith((".fcpxml", ".otio", ".edl")) for f in files):
        return []
    return [
        "",
        "Timeline files:",
        "  - *_markers.fcpxml / *_markers.otio: the cleaned mix as one clip, with a marker per segment",
        "    (category, confidence, description, transcript).",
        "  - *_cuts_<category>.edl: cut list per category stem; overlapping segments of one category are merged.",
        "  Media is referenced by file name next to the timeline file; relink if your editor asks.",
    ]
