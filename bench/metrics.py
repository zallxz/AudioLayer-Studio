"""Metrics for AudioLayer Bench (pure numpy, no extra dependencies)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

SILENT_DB = -60.0  # a reference quieter than this (RMS dBFS) is treated as absent
TRIVIAL_DB = 40.0  # baseline SI-SDR above this = the reference already *is* the mixture; nothing to separate


def rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12))


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant SDR in dB (higher is better). NaN when the reference is silent."""
    n = min(len(est), len(ref))
    est, ref = est[:n].astype(np.float64), ref[:n].astype(np.float64)
    est, ref = est - est.mean(), ref - ref.mean()
    rr = float(np.dot(ref, ref))
    if rr < 1e-10:
        return float("nan")
    target = (np.dot(est, ref) / rr) * ref
    noise = est - target
    return float(10 * np.log10((np.dot(target, target) + 1e-12) / (np.dot(noise, noise) + 1e-12)))


def frames(events: Iterable[dict[str, Any]], cats: set[str], duration: float, hop: float = 1.0,
           min_overlap: float = 0.1) -> np.ndarray:
    """Segment-based activity (DCASE style): frame i is on if an event of ``cats`` overlaps it ≥ min_overlap s."""
    n = int(np.ceil(duration / hop))
    on = np.zeros(n, bool)
    for e in events:
        if e["category"] not in cats:
            continue
        for i in range(max(0, int(e["start"] // hop)), min(n, int(np.ceil(e["end"] / hop)))):
            if min(e["end"], (i + 1) * hop) - max(e["start"], i * hop) >= min_overlap:
                on[i] = True
    return on


def prf(gt: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return from_counts(int(np.sum(gt & pred)), int(np.sum(~gt & pred)), int(np.sum(gt & ~pred)))


def from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def sum_prf(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    """Micro-average: add the counts of several scenes, then compute precision/recall/F1."""
    tp = fp = fn = 0
    for r in rows:
        tp, fp, fn = tp + int(r["tp"]), fp + int(r["fp"]), fn + int(r["fn"])
    return from_counts(tp, fp, fn)


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))
