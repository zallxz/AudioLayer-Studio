"""Download and cache the openly licensed source material for AudioLayer Bench.

Only material that allows commercial use is selected:

* dialogue  — FLEURS (Google), Indonesian + English test splits, CC BY 4.0
* effects   — FSD50K eval split (Freesound), clips licensed CC0 or CC BY only
* music     — Kevin MacLeod (incompetech.com), CC BY 4.0

Nothing here is committed to git. Files land in the cache directory
(default ``~/.cache/audiolayer-bench``) with a ``sources.json`` that records the
licence and attribution of every file, and the SHA-256 it was downloaded with.
Selection is deterministic (sorted ids, fixed counts), so two machines build the
same benchmark.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SR = 48000
CACHE = Path(os.environ.get("AUDIOLAYER_BENCH_CACHE", str(Path.home() / ".cache" / "audiolayer-bench"))).expanduser()

FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{lang}/{part}"
FSD = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/{path}"
INCOMPETECH = "https://incompetech.com/music/royalty-free/mp3-royaltyfree/{title}.mp3"

SPEECH_LANGS = {"id_id": 24, "en_us": 24}
SOURCES_VERSION = 3  # v2+: utterances that carry mains hum are skipped (15 of the first 24 Indonesian ones did)


def has_mains_hum(x: np.ndarray) -> bool:
    """True if a recording carries a steady 50/60 Hz mains line (the same test AudioLayer uses)."""
    from audiolayer.audio.quality import mains_hum

    return mains_hum(x, SR) is not None


MUSIC_TITLES = [
    "Comfortable Mystery 4", "Clean Soul", "Dreamy Flashback", "Long Note Four", "Meditation Impromptu 01",
    "Investigations", "Lightless Dawn", "Peaceful Desolation", "Carefree", "Wallpaper", "Inspired",
    "Heartwarming", "Midnight Tale", "Thinking Music", "Ghost Story", "Dark Fog", "Hitman", "Sneaky Snitch",
    "Impact Prelude",
]
# FSD50K classes used for effects. "event" = short foreground sounds, "ambience" = beds.
SFX_CLASSES = {
    "event": ["Walk_and_footsteps", "Door", "Knock", "Glass", "Dog", "Bird_vocalization_and_bird_call_and_bird_song",
              "Car_passing_by", "Explosion", "Gunshot_and_gunfire", "Thunder", "Crash_cymbal", "Slam",
              "Typing", "Tick-tock", "Bicycle_bell", "Hammer", "Splash_and_splatter", "Zipper_(clothing)"],
    "ambience": ["Rain", "Wind", "Stream", "Waves_and_surf", "Traffic_noise_and_roadway_noise", "Fire", "Crackle"],
}
SFX_PER_CLASS = 3
# Never use effect clips that also carry these labels (they would leak into dialogue/music).
SFX_EXCLUDE = {"Speech", "Human_voice", "Singing", "Music", "Musical_instrument", "Male_speech_and_man_speaking",
               "Female_speech_and_woman_speaking", "Conversation", "Chatter", "Crowd", "Laughter", "Child_speech_and_kid_speaking",
               "Whispering", "Shout", "Yell", "Screaming", "Giggle", "Cheering", "Applause"}


def _get(url: str, *, stream: bool = False, timeout: int = 120) -> Any:
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-https source URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "audiolayer-bench/1"})  # noqa: S310 — https checked above
    r = urllib.request.urlopen(req, timeout=timeout)  # noqa: S310
    return r if stream else r.read()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _to48k_mono(data: bytes) -> np.ndarray:
    """Decode any audio bytes with ffmpeg (from AudioLayer's own resolver) to 48 kHz mono float32."""
    import subprocess

    from audiolayer.audio.ffmpeg import ffmpeg_bin

    p = subprocess.run([ffmpeg_bin(), "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
                       input=data, capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def _save(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x.astype(np.float32), SR, subtype="FLOAT")


def fetch_speech(meta: list[dict[str, Any]]) -> None:
    for lang, n in SPEECH_LANGS.items():
        tsv = _get(FLEURS.format(lang=lang, part="test.tsv")).decode("utf-8")
        rows = {r[1]: r for r in csv.reader(io.StringIO(tsv), delimiter="\t") if len(r) > 3}
        got = 0
        with _get(FLEURS.format(lang=lang, part="audio/test.tar.gz"), stream=True, timeout=300) as resp:
            with tarfile.open(fileobj=resp, mode="r|gz") as tf:  # streamed: stops after n files
                seen: set[str] = set()
                for m in tf:
                    name = Path(m.name).name
                    if not m.isfile() or not name.endswith(".wav") or name not in rows or rows[name][0] in seen:
                        continue
                    seen.add(rows[name][0])  # FLEURS repeats a sentence with several speakers — keep one
                    b = tf.extractfile(m).read()  # type: ignore[union-attr]
                    x = _to48k_mono(b)
                    if has_mains_hum(x):
                        continue  # the dialogue stem must be clean, or "removing hum" is scored as damage
                    out = CACHE / "speech" / lang / name
                    _save(out, x)
                    meta.append({"kind": "speech", "lang": lang, "file": str(out.relative_to(CACHE)), "sha256": _sha(b),
                                 "text": rows[name][2], "source": "FLEURS (google/fleurs)", "license": "CC BY 4.0",
                                 "attribution": f"FLEURS {lang} test/{name}, Google, CC BY 4.0"})
                    got += 1
                    if got >= n:
                        break


def fetch_music(meta: list[dict[str, Any]]) -> None:
    for t in MUSIC_TITLES:
        b = _get(INCOMPETECH.format(title=urllib.parse.quote(t)), timeout=300)
        out = CACHE / "music" / (t.replace(" ", "_") + ".wav")
        _save(out, _to48k_mono(b))
        meta.append({"kind": "music", "file": str(out.relative_to(CACHE)), "sha256": _sha(b), "title": t,
                     "source": "incompetech.com", "license": "CC BY 4.0",
                     "attribution": f'"{t}" Kevin MacLeod (incompetech.com), licensed under Creative Commons: By Attribution 4.0'})


def _license_ok(lic: str) -> bool:
    lic = lic.lower()
    return ("publicdomain/zero" in lic or "/by/" in lic) and "-nc" not in lic and "sampling" not in lic


def fetch_sfx(meta: list[dict[str, Any]]) -> None:
    info = json.loads(_get(FSD.format(path="metadata/eval_clips_info_FSD50K.json"), timeout=300))
    labels = list(csv.DictReader(io.StringIO(_get(FSD.format(path="labels/eval.csv")).decode("utf-8"))))
    for kind, classes in SFX_CLASSES.items():
        for cls in classes:
            picked = 0
            for row in sorted(labels, key=lambda r: int(r["fname"])):
                labs = set(row["labels"].split(","))
                if cls not in labs or labs & SFX_EXCLUDE:
                    continue
                ci = info.get(row["fname"], {})
                if not _license_ok(ci.get("license", "")):
                    continue
                b = _get(FSD.format(path=f"clips/eval/{row['fname']}.wav"))
                out = CACHE / "sfx" / kind / f"{cls}_{row['fname']}.wav"
                _save(out, _to48k_mono(b))
                meta.append({"kind": "sfx", "sfx_kind": kind, "class": cls, "file": str(out.relative_to(CACHE)),
                             "sha256": _sha(b), "source": "FSD50K (Freesound)", "license": ci["license"],
                             "attribution": f'"{ci.get("title", row["fname"])}" by {ci.get("uploader", "?")} '
                                            f'(freesound.org/s/{row["fname"]}), {ci["license"]}'})
                picked += 1
                if picked >= SFX_PER_CLASS:
                    break


def ensure_sources(force: bool = False) -> list[dict[str, Any]]:
    """Fetch everything once; later calls read the cached ``sources.json``."""
    idx = CACHE / "sources.json"
    old: list[dict[str, Any]] = []
    if idx.exists() and not force:
        d = json.loads(idx.read_text())
        if isinstance(d, dict) and d.get("version") == SOURCES_VERSION:
            return list(d["files"])
        old = d if isinstance(d, list) else list(d.get("files", []))  # older cache: refresh speech only
    meta: list[dict[str, Any]] = []
    if old:
        import shutil

        shutil.rmtree(CACHE / "speech", ignore_errors=True)
        fetch_speech(meta)
        meta += [m for m in old if m["kind"] != "speech"]
    else:
        fetch_speech(meta)
        fetch_music(meta)
        fetch_sfx(meta)
    CACHE.mkdir(parents=True, exist_ok=True)
    idx.write_text(json.dumps({"version": SOURCES_VERSION, "files": meta}, indent=1, ensure_ascii=False))
    return meta


if __name__ == "__main__":
    m = ensure_sources(force="--force" in os.sys.argv)
    from collections import Counter

    print(Counter(x["kind"] for x in m), "→", CACHE)
