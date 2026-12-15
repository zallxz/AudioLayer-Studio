"""Batch processing: the REST job (several projects) and the `audiolayer batch` CLI (several files)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from audiolayer import cli
from audiolayer.api.app import create_app
from audiolayer.config import get_settings
from audiolayer.core.schemas import AnalyzeOptions

from conftest import SR, wait_job


def _analyzed(service, scene, name="scene.wav"):
    pr = service.create_from_file(scene["mix"], name, "local", move=False)
    j = wait_job(service, service.analyze(pr.id, AnalyzeOptions(transcribe=False), "local").id)
    assert j.status == "succeeded", j.error
    return pr.id


def _poll(c: TestClient, job_id: str) -> dict:
    for _ in range(600):
        j = c.get(f"/api/jobs/{job_id}").json()
        if j["status"] not in ("queued", "running"):
            return j
        time.sleep(0.05)
    raise TimeoutError


def test_batch_api(service, scene):
    app = create_app(service.settings, service)
    with TestClient(app) as c:
        p1 = _analyzed(service, scene)
        pending = service.create_from_file(scene["mix"], "second.wav", "local", move=False)  # uploaded, not analyzed
        r = c.post("/api/batch", json={"project_ids": [p1, pending.id, p1], "preset": "remove_music",
                                       "export": {"items": ["mix", "timeline"], "zip": True}})
        assert r.status_code == 200, r.text
        j = _poll(c, r.json()["id"])
        assert j["status"] == "succeeded", j["error"]
        res = j["result"]
        assert res["ok"] == 1 and res["skipped"] == 1 and res["failed"] == 0
        assert len(res["items"]) == 2  # duplicate ids are collapsed
        ok = res["items"][0]
        assert ok["project_id"] == p1 and ok["removed"] == ["bgm", "music"] and ok["zip"]
        assert any(f.endswith(".otio") for f in ok["files"])
        assert c.get(f"/api/projects/{p1}/files/{ok['zip']}").status_code == 200
        assert "analyze it first" in res["items"][1]["reason"]
        assert service.get(p1, "local").mix.removed == ["bgm", "music"]
        # invalid requests are refused before a job starts
        assert c.post("/api/batch", json={"project_ids": [p1], "preset": "nope"}).status_code == 404
        assert c.post("/api/batch", json={"project_ids": ["prj_missing"]}).status_code == 404
        assert c.post("/api/batch", json={"project_ids": []}).status_code == 409
        assert c.post("/api/batch", json={"project_ids": [p1], "remove": ["drums"]}).status_code == 422  # schema


def test_batch_api_failure_does_not_stop_the_rest(service, scene, monkeypatch):
    p1 = _analyzed(service, scene)
    p2 = _analyzed(service, scene, "other.wav")

    from audiolayer.core import service as service_mod
    from audiolayer.core.schemas import ExportOptions

    real = service_mod.export_project

    calls = {"n": 0}

    def flaky(store, project_id, opts, ctx):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return real(store, project_id, opts, ctx)

    monkeypatch.setattr(service_mod, "export_project", flaky)
    job = service.batch([p1, p2], "local", preset="remove_noise", opts=ExportOptions(items=["mix"], zip=False))
    j = wait_job(service, job.id, timeout=120)
    assert j.status == "succeeded", j.error
    assert j.result["failed"] == 1 and j.result["ok"] == 1
    assert "boom" in j.result["items"][0]["error"]
    assert j.result["items"][1]["status"] == "ok"


def test_cli_batch(tmp_path: Path, monkeypatch, capsys):
    clips = tmp_path / "clips"
    clips.mkdir()
    t = np.arange(int(SR * 2)) / SR
    for name in ("a.wav", "b.wav"):
        sf.write(str(clips / name), np.repeat((0.1 * np.sin(2 * np.pi * 440 * t))[:, None], 2, axis=1), SR, subtype="FLOAT")
    (clips / "notes.txt").write_text("not media")
    out = tmp_path / "out"
    monkeypatch.setenv("AUDIOLAYER_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("AUDIOLAYER_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("AUDIOLAYER_ALLOW_MODEL_DOWNLOAD", "false")
    get_settings.cache_clear()
    try:
        args = ["batch", str(clips), "--no-separate", "--no-transcribe", "--json", "--out", str(out)]
        assert cli.main(args) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["ok"] == 2 and report["failed"] == 0 and report["skipped"] == 0
        assert [Path(r["file"]).name for r in report["results"]] == ["a.wav", "b.wav"]  # the .txt is ignored
        assert (out / "a_audiolayer" / ".audiolayer_done").exists()
        assert (out / "b_audiolayer" / "scene_mix.wav").exists() or any((out / "b_audiolayer").iterdir())
        assert (out / "batch_report.json").exists()

        # a broken file fails on its own; finished files are skipped
        (clips / "broken.mp4").write_bytes(b"\x00" * 300)
        assert cli.main([*args, "--skip-existing"]) == 1
        report = json.loads(capsys.readouterr().out)
        assert report["skipped"] == 2 and report["failed"] == 1 and report["ok"] == 0
        assert Path(report["results"][2]["file"]).name == "broken.mp4" and report["results"][2]["error"]
    finally:
        get_settings.cache_clear()


def test_cli_collect_inputs_and_remove_validation(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.wav").write_bytes(b"")
    (tmp_path / "sub" / "b.mp4").write_bytes(b"")
    (tmp_path / "sub" / "c.txt").write_bytes(b"")
    found = cli._collect_inputs([str(tmp_path)])
    assert [p.name for p in found] == ["a.wav", "b.mp4"]
    with pytest.raises(SystemExit):
        cli._collect_inputs([str(tmp_path / "missing")])
    with pytest.raises(SystemExit):
        cli._parse_remove("bgm,drums")
    assert cli._parse_remove("bgm, music") == ["bgm", "music"]
    assert cli.build_parser().parse_args(["batch", "x", "y", "--preset", "remove_music"]).fn is cli.cmd_batch
