"""Regression gate: compare a benchmark run with the recorded thresholds.

    python -m bench.check bench/results/ci.json                 # exit 1 if anything regressed
    python -m bench.check --make-thresholds bench/results/baseline-onnx.json --subset ci

Thresholds are the baseline numbers on the same scenes minus a tolerance (SI-SDRi −1 dB, F1 −0.05),
so noise between runs passes and real regressions fail. Re-make them deliberately when a change is
meant to move the numbers (and say so in the PR).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .run import DET, TASKS, summarize

ROOT = Path(__file__).resolve().parent
THRESHOLDS = ROOT / "thresholds.json"
SDR_TOL, F1_TOL = 1.0, 0.05


def _rows(results: dict[str, Any], subset: str) -> list[dict[str, Any]]:
    rows = results["scenes"]
    if subset == "ci":
        seen: set[str] = set()
        rows = [r for r in rows if not (r["type"] in seen or seen.add(r["type"]))]  # type: ignore[func-returns-value]
    return rows


def make(results_path: Path, subset: str) -> dict[str, Any]:
    res = json.loads(results_path.read_text())
    rows = _rows(res, subset)
    s = summarize(rows)
    th: dict[str, Any] = {"from": results_path.name, "engine": res["meta"]["engine"], "subset": subset,
                          "scenes": [r["id"] for r in rows], "tasks": {}, "detection": {}}
    for t in TASKS:
        v = s["tasks"][t]["si_sdri"]
        if v is not None:
            th["tasks"][t] = {"si_sdri_min": round(v - SDR_TOL, 2)}
    for name in DET:
        v = s["detection"][name]["f1"]
        if isinstance(v, float) and v == v:
            th["detection"][name] = {"f1_min": round(max(0.0, v - F1_TOL), 3)}
    return th


def check(results_path: Path, th: dict[str, Any]) -> list[str]:
    res = json.loads(results_path.read_text())
    rows = [r for r in res["scenes"] if r["id"] in set(th["scenes"])]
    s = summarize(rows)
    fails = []
    for t, lim in th["tasks"].items():
        v = s["tasks"][t]["si_sdri"]
        ok = v is not None and v >= lim["si_sdri_min"]
        print(f"{'ok  ' if ok else 'FAIL'} {t:<18} SI-SDRi {v} (min {lim['si_sdri_min']})")
        if not ok:
            fails.append(t)
    for name, lim in th["detection"].items():
        v = s["detection"][name]["f1"]
        ok = isinstance(v, float) and v >= lim["f1_min"]
        print(f"{'ok  ' if ok else 'FAIL'} detect {name:<11} F1 {v} (min {lim['f1_min']})")
        if not ok:
            fails.append(f"detect:{name}")
    if s["failed"]:
        fails.append(f"{s['failed']} scenes failed")
    return fails


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--make-thresholds", action="store_true")
    ap.add_argument("--subset", default="ci", choices=["all", "ci"])
    a = ap.parse_args()
    if a.make_thresholds:
        th = make(Path(a.results), a.subset)
        THRESHOLDS.write_text(json.dumps(th, indent=1) + "\n")
        print(json.dumps(th, indent=1))
        return
    fails = check(Path(a.results), json.loads(THRESHOLDS.read_text()))
    print("\nREGRESSION: " + ", ".join(fails) if fails else "\nNo regressions.")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
