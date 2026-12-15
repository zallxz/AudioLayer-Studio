"""Manual segment editing: add, split, merge, delete, and how hand-drawn segments route audio."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from audiolayer.core.errors import Conflict, NotFound
from audiolayer.core.schemas import AnalyzeOptions, Segment
from audiolayer.separation.mixer import category_weights

from conftest import SR, wait_job


@pytest.fixture
def analyzed(service, scene):
    pr = service.create_from_file(scene["mix"], "scene.wav", "local", move=False)
    j = wait_job(service, service.analyze(pr.id, AnalyzeOptions(transcribe=False), "local").id)
    assert j.status == "succeeded", j.error
    return service.get(pr.id, "local")


def _read(p):
    x, _ = sf.read(str(p), dtype="float32", always_2d=True)
    return x


def _rms(x):
    return float(np.sqrt(np.mean(x**2)))


def test_manual_segment_wins_over_detected_on_the_same_stream():
    t = np.arange(0, 10, 0.1, dtype=np.float32)
    detected = Segment(category="bgm", start=0.0, end=10.0, confidence=0.9, stream="music")
    manual = Segment(category="music", start=2.0, end=5.0, confidence=1.0, stream="music", manual=True)
    w = category_weights(t, "music", [detected, manual])
    inside = (t > 2.5) & (t < 4.5)
    outside = (t > 6.0) & (t < 9.0)
    assert np.allclose(w["music"][inside], 1.0) and np.allclose(w["bgm"][inside], 0.0)
    assert np.allclose(w["bgm"][outside], 1.0) and np.allclose(w["music"][outside], 0.0)
    # without a manual segment nothing changes
    w2 = category_weights(t, "music", [detected])
    assert np.allclose(w2["bgm"], 1.0)


def test_create_segment_reroutes_the_stem(service, analyzed):
    st = service.store
    before = _rms(_read(st.path(analyzed.id, "stems", "bgm.flac")))
    assert before > 0.01
    res = service.create_segment(analyzed.id, "local", category="music", start=0.0, end=10.0)
    seg = res["segment"]
    assert seg["manual"] and seg["edited"] and seg["stream"] == "music" and seg["confidence"] == 1.0
    assert res["render_job"] and res["note"] is None
    j = wait_job(service, res["render_job"]["id"])
    assert j.status == "succeeded", j.error
    assert _rms(_read(st.path(analyzed.id, "stems", "music.flac"))) > 0.01
    assert np.max(np.abs(_read(st.path(analyzed.id, "stems", "bgm.flac")))) < 1e-3
    # the whole list comes back, so a client can replace its state in one go
    assert len(res["segments"]) == len(service.get(analyzed.id, "local").segments)
    # undo removes it again
    pr = service.undo(analyzed.id, "local")
    assert not any(s.manual for s in pr.segments)


def test_create_segment_validates_bounds(service, analyzed):
    with pytest.raises(Conflict):
        service.create_segment(analyzed.id, "local", category="sfx", start=3.0, end=3.0)
    with pytest.raises(Conflict):  # clamped to the 10 s media, then too short
        service.create_segment(analyzed.id, "local", category="sfx", start=9.99, end=12.0)
    with pytest.raises(NotFound):
        service.create_segment(analyzed.id, "local", category="drums", start=1.0, end=2.0)
    res = service.create_segment(analyzed.id, "local", category="sfx", start=-2.0, end=1.0)
    assert res["segment"]["start"] == 0.0 and res["segment"]["end"] == 1.0
    res = service.create_segment(analyzed.id, "local", category="sfx", start=2.0, end=1.0)  # reversed is accepted
    assert res["segment"]["start"] == 1.0 and res["segment"]["end"] == 2.0


def test_split_and_merge(service, analyzed):
    bgm = next(s for s in analyzed.segments if s.category == "bgm")
    mid = round((bgm.start + bgm.end) / 2, 3)
    res = service.split_segment(analyzed.id, bgm.id, "local", mid)
    parts = [s for s in res["segments"] if s["category"] == "bgm"]
    assert len(parts) == 2
    head = next(s for s in parts if s["id"] == bgm.id)
    tail = next(s for s in parts if s["id"] != bgm.id)
    assert head["end"] == mid and tail["start"] == mid and tail["end"] == bgm.end
    assert head["edited"] and tail["edited"] and not tail["manual"]
    with pytest.raises(Conflict):
        service.split_segment(analyzed.id, bgm.id, "local", bgm.start)  # nothing to cut off
    with pytest.raises(NotFound):
        service.split_segment(analyzed.id, "seg_missing", "local", 1.0)
    # merge them back
    res = service.merge_segments(analyzed.id, "local", [head["id"], tail["id"]])
    merged = next(s for s in res["segments"] if s["id"] == bgm.id)
    assert merged["start"] == bgm.start and merged["end"] == bgm.end and "merged" in merged["flags"]
    assert len([s for s in res["segments"] if s["category"] == "bgm"]) == 1
    dlg = next(s for s in res["segments"] if s["category"] == "dialogue")
    with pytest.raises(Conflict):  # different categories
        service.merge_segments(analyzed.id, "local", [bgm.id, dlg["id"]])
    with pytest.raises(Conflict):  # fewer than two
        service.merge_segments(analyzed.id, "local", [bgm.id])
    with pytest.raises(NotFound):
        service.merge_segments(analyzed.id, "local", [bgm.id, "seg_missing"])


def test_delete_segment_and_undo(service, analyzed):
    dlg = next(s for s in analyzed.segments if s.category == "dialogue")
    n = len(analyzed.segments)
    res = service.delete_segment(analyzed.id, dlg.id, "local")
    assert res["deleted"] == dlg.id and len(res["segments"]) == n - 1 and res["segment"] is None
    j = wait_job(service, res["render_job"]["id"])
    assert j.status == "succeeded", j.error
    # the audio it covered is not lost: the voice stream falls back to its default category (dialogue),
    # so the speech that was in the deleted segment is still in the dialogue stem
    dlg_stem = _read(service.store.path(analyzed.id, "stems", "dialogue.flac"))[:, 0]
    assert np.max(np.abs(dlg_stem[int(2.2 * SR) : int(4.8 * SR)])) > 0.01
    pr = service.undo(analyzed.id, "local")
    assert len(pr.segments) == n and any(s.id == dlg.id for s in pr.segments)
    with pytest.raises(NotFound):
        service.delete_segment(analyzed.id, "seg_x", "local")


def test_reset_drops_hand_drawn_segments(service, analyzed):
    service.create_segment(analyzed.id, "local", category="music", start=0.0, end=10.0)
    pr = service.reset_edits(analyzed.id, "local")
    assert not any(s.manual for s in pr.segments)
    assert pr.mix.removed == []


def test_detection_only_project_accepts_edits_without_rendering(detect_only_service, scene):
    svc = detect_only_service
    pr = svc.create_from_file(scene["mix"], "scene.wav", "local", move=False)
    j = wait_job(svc, svc.analyze(pr.id, AnalyzeOptions(transcribe=False), "local").id)
    assert j.status == "succeeded", j.error
    res = svc.create_segment(pr.id, "local", category="music", start=0.0, end=5.0)
    assert res["segment"]["stream"] == "mix" and "not_removable" in res["segment"]["flags"]
    assert res["render_job"] is None and res["note"]


def test_audio_untouched_by_edits(service, analyzed):
    """Editing only changes segments: the master and the streams are never rewritten."""
    st = service.store
    master = _read(st.path(analyzed.id, "audio", "master.wav")).copy()
    bgm = next(s for s in analyzed.segments if s.category == "bgm")
    service.split_segment(analyzed.id, bgm.id, "local", 5.0)
    service.create_segment(analyzed.id, "local", category="music", start=0.0, end=1.0)
    service.delete_segment(analyzed.id, bgm.id, "local")
    np.testing.assert_allclose(_read(st.path(analyzed.id, "audio", "master.wav")), master, atol=0)
    assert int(SR) > 0
