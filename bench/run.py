"""Run AudioLayer on AudioLayer Bench and score it.

    python -m bench.run --engine onnx --tag baseline-onnx
    python -m bench.run --engine torch --limit 4          # quick look

Uses the same service as the CLI, web app and Claude integrations, so the numbers describe what a
user gets. For each scene it analyzes the mixture once, then renders the export presets and scores:

* removal tasks — SI-SDR of the exported mix against the ground truth of what should remain, and the
  improvement (SI-SDRi) over doing nothing;
* streams — SI-SDR of the internal voice/music/fx/noise streams against their true stems;
* detection — segment-based (1 s) precision/recall/F1 per category from the timeline;
* gibberish — whether time-reversed utterances get the ``unintelligible`` flag (and normal ones don't);
* speed — analysis seconds per second of audio.

Writes ``bench/results/<tag>.json`` (every number) and ``<tag>.md`` (summary table).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .metrics import SILENT_DB, TRIVIAL_DB, frames, overlap, prf, rms_db, si_sdr, sum_prf

ROOT = Path(__file__).resolve().parent
CATS = ("dialogue", "bgm", "music", "sfx", "noise")
# preset → ground-truth stems that should remain, and the categories it removes
TASKS = {
    "remove_music": (("dialogue", "sfx", "noise"), ("bgm", "music")),
    "dialogue_only": (("dialogue",), ("bgm", "music", "sfx", "noise")),
    "music_and_effects": (("bgm", "music", "sfx", "noise"), ("dialogue",)),
    "remove_noise": (("dialogue", "bgm", "music", "sfx"), ("noise",)),
    "remove_sfx": (("dialogue", "bgm", "music", "noise"), ("sfx",)),
}
STREAMS = {"voice": ("dialogue",), "music": ("bgm", "music"), "fx": ("sfx",), "noise": ("noise",)}
DET = {"dialogue": {"dialogue"}, "bgm": {"bgm"}, "music": {"music"}, "music_any": {"bgm", "music"}, "sfx": {"sfx"},
       "noise": {"noise"}}


def mono(p: Path) -> np.ndarray:
    x, _ = sf.read(str(p), dtype="float32", always_2d=True)
    return x.mean(axis=1)


def wait(svc: Any, job_id: str) -> Any:
    while True:
        j = svc.job(job_id, "local")
        if j.status in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.2)


def score_scene(svc: Any, d: Path, transcribe: bool) -> dict[str, Any]:
    from audiolayer.core.schemas import AnalyzeOptions, ExportOptions

    lab = json.loads((d / "labels.json").read_text())
    mix = mono(d / "mixture.wav")
    gt = {c: (mono(d / "stems" / f"{c}.wav") if (d / "stems" / f"{c}.wav").exists() else np.zeros_like(mix)) for c in CATS}
    present = {c for c in CATS if rms_db(gt[c]) > SILENT_DB}

    t0 = time.time()
    pr = svc.create_from_file(d / "mixture.wav", f"{d.name}.wav", "local", move=False)
    job = wait(svc, svc.analyze(pr.id, AnalyzeOptions(separate=True, transcribe=transcribe), "local").id)
    if job.status != "succeeded":
        return {"id": d.name, "type": lab["type"], "error": f"analysis {job.status}: {job.error}"}
    t_an = time.time() - t0
    pr = svc.get(pr.id, "local")
    out: dict[str, Any] = {"id": d.name, "type": lab["type"], "duration": lab["duration"], "present": sorted(present),
                           "rtf": t_an / lab["duration"], "tasks": {}, "streams": {}, "detection": {}}

    # removal tasks — the exported mix a user downloads
    for preset, (keep, drop) in TASKS.items():
        pr = svc.apply_preset(pr.id, preset, "local")
        opts = ExportOptions(items=["mix"], format="wav", remove=list(pr.mix.removed), loudness_preset="none", zip=False)
        ej = wait(svc, svc.export(pr.id, opts, "local").id)
        if ej.status != "succeeded":
            out["tasks"][preset] = {"error": ej.error}
            continue
        f = next(x for x in ej.result["files"] if x.endswith(".wav"))
        est = mono(svc.store.path(pr.id, ej.result["dir"]) / f)
        ref = sum(gt[c] for c in keep)
        if rms_db(ref) <= SILENT_DB:
            continue  # nothing should remain (e.g. dialogue_only on a scene without dialogue)
        target = bool(present & set(drop))
        base = si_sdr(mix, ref)
        s = si_sdr(est, ref)
        out["tasks"][preset] = {"target_present": target, "si_sdr": s, "baseline": base, "si_sdri": s - base}
    svc.apply_preset(pr.id, "clear", "local")

    # internal streams
    for st, cats in STREAMS.items():
        ref = sum(gt[c] for c in cats)
        if rms_db(ref) <= SILENT_DB:
            continue
        est = mono(svc.store.path(pr.id, f"streams/{st}.wav"))
        s, base = si_sdr(est, ref), si_sdr(mix, ref)
        out["streams"][st] = {"si_sdr": s, "baseline": base, "si_sdri": s - base}

    # detection on the timeline
    pred = [{"category": s.category, "start": s.start, "end": s.end} for s in pr.segments]
    for name, cats in DET.items():
        g = frames(lab["events"], cats, lab["duration"])
        p = frames(pred, cats, lab["duration"])
        out["detection"][name] = prf(g, p)

    # gibberish flags, per true utterance
    flagged = [s for s in pr.segments if s.category == "dialogue" and "unintelligible" in s.flags]
    gib = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for e in lab["events"]:
        if e["category"] != "dialogue":
            continue
        hit = any(overlap(e["start"], e["end"], s.start, s.end) >= 0.5 * (e["end"] - e["start"]) for s in flagged)
        key = ("tp" if hit else "fn") if e.get("gibberish") else ("fp" if hit else "tn")
        gib[key] += 1
    out["gibberish"] = gib
    out["segments"] = [{"category": s.category, "start": round(s.start, 2), "end": round(s.end, 2),
                        "confidence": s.confidence, "flags": s.flags} for s in pr.segments]
    svc.delete(pr.id, "local")  # stems + exports are ~30 MB per scene; keep the workspace small
    return out


def ci_subset(scenes: list[Path]) -> list[Path]:
    """First scene of every scene type — small enough for CI, still covers every case."""
    seen: set[str] = set()
    out = []
    for d in scenes:
        t = json.loads((d / "labels.json").read_text())["type"]
        if t not in seen:
            seen.add(t)
            out.append(d)
    return out


def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x == x]
    return round(statistics.fmean(xs), 2) if xs else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if "error" not in r]
    s: dict[str, Any] = {"scenes": len(rows), "failed": len(rows) - len(ok), "tasks": {}, "tasks_no_harm": {},
                         "streams": {}, "detection": {}}
    for t in TASKS:
        hit = [r["tasks"][t] for r in ok if t in r["tasks"] and "error" not in r["tasks"][t]]
        on = [x for x in hit if x["target_present"] and x["baseline"] < TRIVIAL_DB]
        off = [x for x in hit if not x["target_present"]]
        s["tasks"][t] = {"n": len(on), "si_sdr": _mean([x["si_sdr"] for x in on]), "si_sdri": _mean([x["si_sdri"] for x in on])}
        s["tasks_no_harm"][t] = {"n": len(off), "si_sdr": _mean([x["si_sdr"] for x in off])}
    for st in STREAMS:
        xs = [r["streams"][st] for r in ok if st in r["streams"] and r["streams"][st]["baseline"] < TRIVIAL_DB]
        s["streams"][st] = {"n": len(xs), "si_sdr": _mean([x["si_sdr"] for x in xs]), "si_sdri": _mean([x["si_sdri"] for x in xs])}
    for name in DET:
        m = sum_prf(r["detection"][name] for r in ok)
        s["detection"][name] = {k: (round(v, 3) if isinstance(v, float) and v == v else v) for k, v in m.items()}
    s["by_type"] = {}
    for typ in sorted({r["type"] for r in ok}):
        rs = [r for r in ok if r["type"] == typ]
        s["by_type"][typ] = {
            t: _mean([r["tasks"][t]["si_sdri"] for r in rs if t in r["tasks"] and "error" not in r["tasks"][t]
                      and r["tasks"][t]["target_present"] and r["tasks"][t]["baseline"] < TRIVIAL_DB])
            for t in ("remove_music", "dialogue_only", "remove_noise", "remove_sfx")}
    g = {k: sum(r["gibberish"][k] for r in ok) for k in ("tp", "fp", "fn", "tn")}
    s["gibberish"] = g
    s["rtf"] = _mean([r["rtf"] for r in ok])
    return s


def markdown(tag: str, s: dict[str, Any], meta: dict[str, Any]) -> str:
    f = lambda v: "—" if v is None or v != v else (f"{v:.2f}" if isinstance(v, float) else str(v))  # noqa: E731
    L = [f"## {tag}", "", f"{meta['dataset']} · {s['scenes']} scenes ({s['failed']} failed) · engine `{meta['engine']}` · "
         f"{meta['models']} · {meta['machine']} · analysis {f(s['rtf'])}× real time", "",
         "**Removal (exported mix vs. what should remain)** — SI-SDR dB, higher is better; SI-SDRi = gain over doing nothing", "",
         "| preset | scenes | SI-SDR | SI-SDRi | no-harm SI-SDR (nothing to remove) |", "|---|---|---|---|---|"]
    for t in TASKS:
        a, b = s["tasks"][t], s["tasks_no_harm"][t]
        L.append(f"| `{t}` | {a['n']} | {f(a['si_sdr'])} | {f(a['si_sdri'])} | {f(b['si_sdr'])} (n={b['n']}) |")
    L += ["", "**Streams** (internal voice / music / fx / noise vs. true stems)", "", "| stream | scenes | SI-SDR | SI-SDRi |",
          "|---|---|---|---|"]
    for st in STREAMS:
        a = s["streams"][st]
        L.append(f"| {st} | {a['n']} | {f(a['si_sdr'])} | {f(a['si_sdri'])} |")
    L += ["", "**Detection** (1 s segments, micro-averaged)", "", "| category | precision | recall | F1 |", "|---|---|---|---|"]
    for name in DET:
        a = s["detection"][name]
        L.append(f"| {name} | {f(a['precision'])} | {f(a['recall'])} | {f(a['f1'])} |")
    L += ["", "**SI-SDRi by scene type** (dB)", "", "| type | remove_music | dialogue_only | remove_noise | remove_sfx |",
          "|---|---|---|---|---|"]
    for typ, v in s["by_type"].items():
        L.append(f"| {typ} | {f(v['remove_music'])} | {f(v['dialogue_only'])} | {f(v['remove_noise'])} | {f(v['remove_sfx'])} |")
    g = s["gibberish"]
    L += ["", f"**Gibberish flag** (per utterance): caught {g['tp']}/{g['tp'] + g['fn']} reversed utterances, "
              f"false flags {g['fp']}/{g['fp'] + g['tn']} normal ones", ""]
    return "\n".join(L)


def rescore(path: Path) -> str:
    """Re-summarise a saved run (after a metric fix) without re-running AudioLayer."""
    res = json.loads(path.read_text())
    res["summary"] = summarize(res["scenes"])
    path.write_text(json.dumps(res, indent=1))
    md = markdown(path.stem, res["summary"], res["meta"])
    path.with_suffix(".md").write_text(md)
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", help="re-summarise an existing results JSON and exit")
    ap.add_argument("--dataset", help="scene folder (default: build alb-v1 seed 1234)")
    ap.add_argument("--engine", default="auto", choices=["auto", "torch", "onnx"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--subset", default="all", choices=["all", "ci"], help="ci = first scene of each type (7 scenes)")
    ap.add_argument("--no-transcribe", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    if a.rescore:
        print(rescore(Path(a.rescore)))
        return

    os.environ["AUDIOLAYER_ENGINE"] = a.engine
    os.environ.setdefault("AUDIOLAYER_WORKSPACE", tempfile.mkdtemp(prefix="alb-ws-"))
    from audiolayer.config import get_settings
    from audiolayer.core.service import AudioLayerService

    from .build import build

    ds = Path(a.dataset) if a.dataset else build()
    scenes = sorted(p for p in ds.iterdir() if (p / "labels.json").exists())
    if a.subset == "ci":
        scenes = ci_subset(scenes)
    if a.limit:
        scenes = scenes[: a.limit]
    svc = AudioLayerService(get_settings())
    c = svc.components
    models = f"{c.classifier.name} · {getattr(c.separator, 'name', 'no separator')} · {getattr(c.asr, 'name', 'no ASR')}"
    tag = a.tag or f"{a.engine}-{time.strftime('%Y%m%d')}"
    rows = []
    try:
        for i, d in enumerate(scenes, 1):
            r = score_scene(svc, d, not a.no_transcribe)
            rows.append(r)
            rm = r.get("tasks", {}).get("remove_music", {}).get("si_sdri", float("nan"))
            status = f"ERROR {r['error']}" if "error" in r else f"remove_music SI-SDRi {rm:.2f}"
            print(f"[{i}/{len(scenes)}] {d.name} {r.get('type')} {status}", flush=True)
    finally:
        svc.jobs.shutdown()
    s = summarize(rows)
    meta = {"dataset": f"{ds.parent.name}/{ds.name}", "engine": a.engine, "models": models,
            "machine": f"{platform.machine()} · {os.cpu_count()} CPU", "date": time.strftime("%Y-%m-%d")}
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{tag}.json").write_text(json.dumps({"meta": meta, "summary": s, "scenes": rows}, indent=1))
    md = markdown(tag, s, meta)
    (outdir / f"{tag}.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
