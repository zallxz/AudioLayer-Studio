"""Build AudioLayer Bench scenes: short mixtures shaped like AI-video audio, with ground-truth stems.

    python -m bench.build [--seed 1234] [--scenes 24]

Every scene is the exact sum of its stems (dialogue, bgm, music, sfx, noise), so separation and
removal can be scored against the truth. ``labels.json`` holds the timed events (what is where),
including which utterances are gibberish (time-reversed speech) and which music is background
(under dialogue) vs foreground.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .sources import CACHE, SR, ensure_sources

VERSION = "alb-v2"  # v2: dialogue sources free of mains hum (see sources.SOURCES_VERSION)
# (scene type, count) for the default 24-scene set
MIX = [("talk_bgm", 5), ("talk_bgm_sfx", 5), ("talk_amb_sfx", 3), ("amb_sfx", 3), ("music_fg", 3),
       ("talk_noisy", 3), ("gibberish", 2)]
CATS = ("dialogue", "bgm", "music", "sfx", "noise")


# ----------------------------------------------------------------------------- signal helpers
def _frames_rms(x: np.ndarray, hop: int = 2400) -> np.ndarray:
    n = max(1, len(x) // hop)
    return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)


def active_rms_db(x: np.ndarray) -> float:
    """RMS (dB) over frames within 30 dB of the loudest frame — the level while the sound is on."""
    r = _frames_rms(x)
    on = r > r.max() * 10 ** (-30 / 20)
    return float(20 * np.log10(np.sqrt(np.mean(r[on] ** 2)) + 1e-12))


def set_level(x: np.ndarray, target_db: float) -> np.ndarray:
    return x * 10 ** ((target_db - active_rms_db(x)) / 20)


def trim_active(x: np.ndarray, rel_db: float = -35.0) -> np.ndarray:
    hop = 480
    r = _frames_rms(x, hop)
    on = np.where(r > r.max() * 10 ** (rel_db / 20))[0]
    if len(on) == 0:
        return x
    return x[max(0, on[0] * hop - 2400): min(len(x), (on[-1] + 1) * hop + 2400)]


def fade(x: np.ndarray, fi: float, fo: float) -> np.ndarray:
    x = x.copy()
    a, b = int(fi * SR), int(fo * SR)
    if a:
        x[:a] *= np.linspace(0, 1, a)
    if b:
        x[-b:] *= np.linspace(1, 0, b)
    return x


def span(x: np.ndarray, start: float, rel_db: float = -35.0) -> tuple[float, float]:
    """Start/end (s) of the audible part of a placed sound."""
    hop = 480
    r = _frames_rms(x, hop)
    on = np.where(r > r.max() * 10 ** (rel_db / 20))[0]
    if len(on) == 0:
        return start, start
    return start + on[0] * hop / SR, start + (on[-1] + 1) * hop / SR


def loop_to(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    xf = int(0.5 * SR)
    out = x.copy()
    while len(out) < n:
        nxt = x.copy()
        ramp = np.linspace(0, 1, xf)
        out[-xf:] = out[-xf:] * (1 - ramp) + nxt[:xf] * ramp
        out = np.concatenate([out, nxt[xf:]])
    return out[:n]


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / SR)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(np.maximum(f, 20.0))
    return np.fft.irfft(spec, n)


def hum(n: int, rng: np.random.Generator) -> np.ndarray:
    f0 = 50.0 if rng.random() < 0.5 else 60.0
    t = np.arange(n) / SR
    return sum(a * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6.28)) for h, a in ((1, 1.0), (2, 0.5), (3, 0.35), (4, 0.2), (5, 0.12)))


# ----------------------------------------------------------------------------- scene builder
class Pool:
    def __init__(self, meta: list[dict[str, Any]], rng: np.random.Generator):
        self.rng = rng
        self.by: dict[str, list[dict[str, Any]]] = {}
        for m in meta:
            key = m["kind"] if m["kind"] != "speech" else f"speech_{m['lang']}"
            key = key if m["kind"] != "sfx" else f"sfx_{m['sfx_kind']}"
            self.by.setdefault(key, []).append(m)
        self.order = {k: list(rng.permutation(len(v))) for k, v in self.by.items()}

    def take(self, key: str) -> tuple[dict[str, Any], np.ndarray]:
        if not self.order[key]:
            self.order[key] = list(self.rng.permutation(len(self.by[key])))
        m = self.by[key][self.order[key].pop()]
        x, _ = sf.read(str(CACHE / m["file"]), dtype="float32")
        return m, x


def build_scene(kind: str, idx: int, pool: Pool, rng: np.random.Generator) -> dict[str, Any]:
    dur = round(float(rng.uniform(10, 20)), 1)
    n = int(dur * SR)
    stems = {c: np.zeros(n, np.float32) for c in CATS}
    events: list[dict[str, Any]] = []
    used: list[dict[str, Any]] = []
    lang = "id_id" if idx % 2 == 0 else "en_us"
    talk = kind in ("talk_bgm", "talk_bgm_sfx", "talk_amb_sfx", "talk_noisy", "gibberish")
    dlg_db = float(rng.uniform(-25, -21))

    def place(cat: str, x: np.ndarray, start: float, extra: dict[str, Any] | None = None, label: bool = True) -> None:
        i = int(start * SR)
        x = x[: n - i]
        stems[cat][i: i + len(x)] += x
        if label:
            s, e = span(x, start)
            if e - s > 0.05:
                events.append({"category": cat, "start": round(s, 3), "end": round(e, 3), **(extra or {})})

    if talk:
        t, k = float(rng.uniform(0.3, 1.5)), 0
        want = 3 if kind == "gibberish" else int(rng.integers(1, 4))
        bad = int(rng.integers(0, 2)) if kind == "gibberish" else -1
        while k < want and t < dur - 1.5:
            m, x = pool.take(f"speech_{lang}")
            x = trim_active(x)
            room = dur - t - 0.3
            if len(x) > room * SR:
                x = fade(x[: int(room * SR)], 0, 0.15)
            gib = k == bad
            if gib:
                x = x[::-1].copy()
            place("dialogue", set_level(x, dlg_db), t, {"gibberish": gib, "lang": lang, "text": None if gib else m["text"]})
            used.append(m)
            t += len(x) / SR + float(rng.uniform(0.4, 1.4))
            k += 1

    def add_bgm(level: float) -> None:
        m, x = pool.take("music")
        b0 = 0.0 if rng.random() < 0.6 else float(rng.uniform(0, 3))
        b1 = dur if rng.random() < 0.6 else dur - float(rng.uniform(0, 3))
        ln = int((b1 - b0) * SR)
        off = int(rng.uniform(5, max(6, len(x) / SR - (b1 - b0) - 5)) * SR)
        seg = fade(loop_to(x[off:], ln), 0.05 if b0 == 0 else 0.6, 0.05 if b1 == dur else 0.8)
        place("bgm", set_level(seg, level), b0)
        used.append(m)

    def add_events(k: int) -> None:
        for _ in range(k):
            m, x = pool.take("sfx_event")
            x = trim_active(x)[: int(rng.uniform(0.4, 3.5) * SR)]
            x = fade(x, 0.01, 0.06)
            start = float(rng.uniform(0, max(0.1, dur - len(x) / SR)))
            place("sfx", set_level(x, float(rng.uniform(-29, -20))), start, {"class": m["class"]})
            used.append(m)

    def add_ambience(level: float) -> None:
        m, x = pool.take("sfx_ambience")
        place("sfx", set_level(fade(loop_to(x, n), 0.05, 0.05), level), 0.0, {"class": m["class"], "ambience": True})
        used.append(m)

    if kind in ("talk_bgm", "talk_bgm_sfx", "gibberish"):
        add_bgm(dlg_db - float(rng.uniform(8, 16)))
    if kind == "talk_bgm_sfx":
        add_events(int(rng.integers(1, 4)))
    if kind == "talk_amb_sfx":
        add_ambience(dlg_db - float(rng.uniform(12, 18)))
        add_events(int(rng.integers(1, 3)))
    if kind == "amb_sfx":
        add_ambience(float(rng.uniform(-34, -28)))
        add_events(int(rng.integers(2, 5)))
    if kind == "music_fg":
        m, x = pool.take("music")
        off = int(rng.uniform(5, max(6, len(x) / SR - dur - 5)) * SR)
        place("music", set_level(fade(loop_to(x[off:], n), 0.05, 0.05), float(rng.uniform(-22, -18))), 0.0)
        used.append(m)
        if rng.random() < 0.5:
            add_events(1)
    if kind == "talk_noisy":
        if rng.random() < 0.5:
            add_bgm(dlg_db - float(rng.uniform(10, 16)))
        nz = np.zeros(n)
        which = ["hiss", "hum", "both"][int(rng.integers(0, 3))]
        if which in ("hiss", "both"):
            nz += set_level(pink(n, rng) if rng.random() < 0.5 else rng.standard_normal(n), float(rng.uniform(-50, -42)))
        if which in ("hum", "both"):
            nz += set_level(hum(n, rng), float(rng.uniform(-48, -40)))
        place("noise", nz.astype(np.float32), 0.0, {"kind": which})

    mix = sum(stems.values())
    g = min(1.0, 0.89 / (np.abs(mix).max() + 1e-9))  # peak ≤ −1 dBFS, same gain on every stem
    stems = {c: s * g for c, s in stems.items()}
    return {"id": f"scene_{idx:03d}", "type": kind, "duration": dur, "lang": lang if talk else None,
            "stems": stems, "events": events, "sources": used}


def build(seed: int = 1234, mix: list[tuple[str, int]] | None = None, out: Path | None = None) -> Path:
    meta = ensure_sources()
    rng = np.random.default_rng(seed)
    pool = Pool(meta, rng)
    out = out or (CACHE / VERSION / f"seed{seed}")
    out.mkdir(parents=True, exist_ok=True)
    index, credits = [], {}
    i = 0
    for kind, count in mix or MIX:
        for _ in range(count):
            sc = build_scene(kind, i, pool, rng)
            d = out / sc["id"]
            (d / "stems").mkdir(parents=True, exist_ok=True)
            mixture = sum(sc["stems"].values())
            sf.write(str(d / "mixture.wav"), mixture.astype(np.float32), SR, subtype="FLOAT")
            present = []
            for c, s in sc["stems"].items():
                if np.abs(s).max() > 1e-6:
                    sf.write(str(d / "stems" / f"{c}.wav"), s.astype(np.float32), SR, subtype="FLOAT")
                    present.append(c)
            lab = {k: v for k, v in sc.items() if k not in ("stems", "sources")}
            lab["present"] = present
            lab["sources"] = [s["attribution"] for s in sc["sources"]]
            (d / "labels.json").write_text(json.dumps(lab, indent=1, ensure_ascii=False))
            index.append({"id": sc["id"], "type": kind, "duration": sc["duration"], "present": present})
            for s in sc["sources"]:
                credits[s["attribution"]] = s["license"]
            i += 1
    (out / "index.json").write_text(json.dumps({"version": VERSION, "seed": seed, "scenes": index}, indent=1))
    lines = [f"# {VERSION} (seed {seed}) — source credits", ""] + [f"- {a}" for a in sorted(credits)]
    (out / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out")
    a = ap.parse_args()
    print(build(a.seed, out=Path(a.out) if a.out else None))
