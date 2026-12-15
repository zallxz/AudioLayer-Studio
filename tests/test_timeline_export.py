"""Editor timelines in exports: FCPXML, OpenTimelineIO and CMX3600 EDL."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import pytest

from audiolayer.core.schemas import AnalyzeOptions, ExportOptions
from audiolayer.export import reports

from conftest import wait_job


@pytest.fixture
def analyzed(service, scene):
    pr = service.create_from_file(scene["mix"], "scene.wav", "local", move=False)
    j = wait_job(service, service.analyze(pr.id, AnalyzeOptions(transcribe=False), "local").id)
    assert j.status == "succeeded", j.error
    return service.get(pr.id, "local")


def test_union_intervals_merges_overlaps():
    class S:
        def __init__(self, a, b):
            self.start, self.end = a, b

    assert reports.union_intervals([S(0, 2), S(1, 3), S(5, 6)]) == [(0, 3), (5, 6)]
    assert reports.union_intervals([S(5, 6), S(0, 2)]) == [(0, 2), (5, 6)]
    assert reports.union_intervals([]) == []


def test_timeline_export_writes_markers_and_cut_lists(service, analyzed):
    opts = ExportOptions(items=["mix", "timeline"], format="wav", zip=False)
    j = wait_job(service, service.export(analyzed.id, opts, "local").id, timeout=120)
    assert j.status == "succeeded", j.error
    d = service.store.path(analyzed.id, j.result["dir"])
    files = j.result["files"]
    assert "scene_markers.fcpxml" in files and "scene_markers.otio" in files
    assert "scene_cuts_dialogue.edl" in files and "scene_cuts_bgm.edl" in files
    assert "scene_cuts_noise.edl" not in files  # no noise segments in this scene
    assert "scene_mix.wav" in files
    assert "Timeline files:" in (d / "README.txt").read_text(encoding="utf-8")

    # FCPXML: well-formed, one marker per segment, media referenced by file name
    root = ET.parse(d / "scene_markers.fcpxml").getroot()
    assert root.tag == "fcpxml"
    clip = root.find(".//asset-clip")
    assert clip is not None and clip.get("name") == "scene_mix.wav"
    assert clip.get("start") == "0s" and clip.get("duration").endswith("s")
    markers = clip.findall("marker")
    assert len(markers) == len(analyzed.segments)
    assert all(m.get("start", "").endswith("s") and m.get("value") for m in markers)
    asset = root.find(".//asset")
    assert asset.get("src") is None  # FCPXML 1.9 has no src on <asset>; the file lives in <media-rep>
    rep = asset.find("media-rep")
    assert rep is not None and rep.get("kind") == "original-media" and rep.get("src") == "scene_mix.wav"
    fmt = root.find(".//format")
    assert fmt.get("audioRate") is None and fmt.get("audioChannels") is None  # not allowed on <format>
    seq = root.find(".//sequence")
    assert seq.get("audioLayout") == "stereo" and seq.get("audioRate") == "48k"  # DTD: 32k | 44.1k | 48k | ...

    # OTIO: a timeline with one audio clip carrying the same markers
    otio = json.loads((d / "scene_markers.otio").read_text(encoding="utf-8"))
    assert otio["OTIO_SCHEMA"] == "Timeline.1"
    track = otio["tracks"]["children"][0]
    assert track["OTIO_SCHEMA"] == "Track.1" and track["kind"] == "Audio"
    clip = track["children"][0]
    assert clip["OTIO_SCHEMA"] == "Clip.2" and len(clip["markers"]) == len(analyzed.segments)
    m = clip["markers"][0]
    assert m["OTIO_SCHEMA"] == "Marker.2" and m["color"] in reports.MARKER_COLORS.values()
    assert m["marked_range"]["start_time"]["rate"] == 48000
    assert clip["media_references"]["DEFAULT_MEDIA"]["target_url"] == "scene_mix.wav"

    # EDL: one event per merged interval, source and record timecodes identical (stems start at 0)
    edl = (d / "scene_cuts_dialogue.edl").read_text(encoding="utf-8")
    assert edl.startswith("TITLE: scene (dialogue)") and "FCM: NON-DROP FRAME" in edl
    events = [ln for ln in edl.splitlines() if ln[:3].isdigit()]
    assert len(events) == 1
    parts = events[0].split()
    assert parts[1] == "DLG" and parts[3] == "C" and parts[4] == parts[6] and parts[5] == parts[7]
    assert "* FROM CLIP NAME: scene_stem_dialogue.wav" in edl


def test_timeline_export_needs_no_separation(service, analyzed):
    j = wait_job(service, service.export(analyzed.id, ExportOptions(items=["timeline"], zip=False), "local").id,
                 timeout=120)
    assert j.status == "succeeded", j.error
    assert any(f.endswith(".otio") for f in j.result["files"])
    assert not any(f.endswith((".wav", ".flac", ".mp3")) for f in j.result["files"])


def test_fcpxml_matches_apple_dtd_when_available(analyzed):
    """Optional: point AUDIOLAYER_FCPXML_DTD at Apple's FCPXML 1.9 DTD to check the real grammar."""
    import os

    dtd_path = os.environ.get("AUDIOLAYER_FCPXML_DTD")
    if not dtd_path:
        pytest.skip("AUDIOLAYER_FCPXML_DTD is not set")
    lxml_etree = pytest.importorskip("lxml.etree")

    with open(dtd_path, "rb") as fh:
        dtd = lxml_etree.DTD(fh)
    root = lxml_etree.fromstring(reports.fcpxml(analyzed, "scene_mix.wav").encode("utf-8"))
    assert dtd.validate(root), [f"line {err.line}: {err.message}" for err in dtd.error_log]
