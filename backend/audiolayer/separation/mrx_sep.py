"""Dialogue / music / effects separation with MERL's MRX (Cocktail Fork, MIT code and checkpoints).

Unlike a vocals/accompaniment model, MRX was trained on soundtracks (Divide and Remaster) to output the
three stems AudioLayer needs: speech, music and sound effects. The separator writes

    vocals.wav         speech stem (all voice)
    music.wav          music stem
    sfx.wav            effects / ambience stem
    accompaniment.wav  music + sfx (for the classifier, same contract as the 2-stem separators)

and ``vocals + music + sfx == master`` exactly. MRX's own masks do not sum to one, so its three estimates are
used as a power map for a soft-mask (Wiener-style, amplitude ratio) re-split of the mixture's STFT: each
time-frequency bin is shared in proportion to the estimates. That makes the stems add up to the input by
construction and measured +0.4 dB dialogue SI-SDR on AudioLayer Bench (vs. dumping the residual into music
and effects).

Two back-ends share the numpy front end: the PyTorch model (``ml`` extra) and the ONNX core (``cloud``
extra; STFT/iSTFT in numpy with the same conventions as ``torch.stft(normalized=True)``).
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np

from ..audio import ffmpeg as ff
from ..audio import io as aio
from ..config import Settings
from ..models.registry import MODELS, ensure_weights, onnx_session
from .base import CancelFn, ProgressFn
from .demucs_onnx import istft, stft

SAMPLE_RATE = 44100
WINDOWS = (1024, 2048, 8192)
HOP = 256
TARGET_LUFS = -27.0  # MRX's training level (Divide and Remaster)
MAX_GAIN_DB = 30.0
CHUNK_S = 15.0
SOURCES = ("music", "speech", "sfx")  # MRX output order
REMIX_NFFT = 4096
REMIX_POWER = 0.5  # 0.5 = amplitude-ratio masks (best on the benchmark), 1.0 = classic Wiener
_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {}


def input_gain(master: Path) -> float:
    """Gain that brings the clip to MRX's training loudness (bounded for near-silent input)."""
    lufs = ff.measure_loudness(master).integrated_lufs
    if lufs is None or not np.isfinite(lufs):
        return 1.0
    db = float(np.clip(TARGET_LUFS - lufs, -MAX_GAIN_DB, MAX_GAIN_DB))
    return float(10 ** (db / 20))


class MrxSeparator:
    """``engine`` = "onnx" (torch-free) or "torch"."""

    def __init__(self, settings: Settings, engine: str = "onnx"):
        self.settings = settings
        self.engine = engine
        key = "mrx-onnx" if engine == "onnx" else "mrx"
        self.name = "mrx-cocktail-fork" + ("-onnx" if engine == "onnx" else "")
        self.license = MODELS[key].license

    # ---- back-ends --------------------------------------------------------------
    def _onnx(self) -> Any:
        with _LOCK:
            if "onnx" not in _CACHE:
                path = ensure_weights(MODELS["mrx-onnx"], self.settings.model_dir,
                                      allow_download=self.settings.allow_model_download)
                _CACHE["onnx"] = onnx_session(path)
            return _CACHE["onnx"]

    def _torch(self) -> Any:
        with _LOCK:
            if "torch" not in _CACHE:
                import torch

                from ..models.mrx_model import MRX

                path = ensure_weights(MODELS["mrx"], self.settings.model_dir,
                                      allow_download=self.settings.allow_model_download)
                m = MRX().eval()
                m.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True))
                _CACHE["torch"] = m
            return _CACHE["torch"]

    @staticmethod
    def remix(x: np.ndarray, est: np.ndarray) -> np.ndarray:
        """Re-split ``x`` (C, L) with soft masks from ``est`` (3, C, L); the result sums to ``x``."""
        from scipy.signal import istft as sp_istft
        from scipy.signal import stft as sp_stft

        kw = {"fs": SAMPLE_RATE, "nperseg": REMIX_NFFT, "noverlap": REMIX_NFFT * 3 // 4, "window": "hann"}
        _, _, z = sp_stft(x, **kw)  # (C, F, T)
        mags = [np.abs(sp_stft(e, **kw)[2]) ** (2 * REMIX_POWER) for e in est]
        total = sum(mags) + 1e-12
        out = np.empty_like(est)
        for k, m in enumerate(mags):
            _, y = sp_istft(z * (m / total), **kw)
            y = np.asarray(y)[..., : x.shape[-1]]
            out[k] = np.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, x.shape[-1] - y.shape[-1])])
        return out

    def separate_array(self, x: np.ndarray) -> np.ndarray:
        """x (channels, L) at 44.1 kHz, already level-normalised -> (3 sources, channels, L), order music/speech/sfx."""
        out = np.zeros((3,) + x.shape, dtype=np.float32)
        for c in range(x.shape[0]):  # channels are independent in MRX; one at a time keeps RAM low
            sig = x[c: c + 1].astype(np.float32)
            if self.engine == "torch":
                import torch

                with torch.no_grad():
                    y = self._torch()(torch.from_numpy(sig))  # (3, 1, L)
                out[:, c] = y[:, 0].numpy()
                continue
            specs = [stft(sig, n, HOP).astype(np.complex64) for n in WINDOWS]  # (1, F, T)
            feeds = {f"mag_{n}": np.abs(s).astype(np.float32) for n, s in zip(WINDOWS, specs, strict=True)}
            masks = self._onnx().run(None, feeds)  # 3 × (1, 3, F, T)
            for spec, mask in zip(specs, masks, strict=True):
                for k in range(3):
                    out[k, c] += istft(mask[0, k][None] * spec, HOP, sig.shape[-1])[0].astype(np.float32)
                del mask
        return out

    # ---- AudioLayer separator contract -------------------------------------------
    def separate(self, master: Path, out_dir: Path, on_progress: ProgressFn | None = None,
                 check_cancel: CancelFn | None = None) -> dict[str, Path]:
        sr, ch, _ = aio.info(master)
        gain = input_gain(master)

        def fn(x: np.ndarray) -> dict[str, np.ndarray]:
            y = aio.resample(x, sr, SAMPLE_RATE).T  # (C, L)
            est = self.remix(y, self.separate_array(y * gain) / gain)  # (3, C, L), sums to y
            stems = {name: aio.fit_length(aio.resample(est[i].T, SAMPLE_RATE, sr), len(x))
                     for i, name in enumerate(SOURCES)}
            speech, music = stems["speech"], stems["music"]
            sfx = x - speech - music  # exact: speech + music + sfx == x (absorbs resampling round-off)
            return {"vocals": speech, "music": music, "sfx": sfx, "accompaniment": music + sfx}

        names = ["vocals", "music", "sfx", "accompaniment"]
        out = {k: out_dir / f"{k}.wav" for k in names}
        aio.process_chunked(master, names, out, fn, chunk_s=min(CHUNK_S, self.settings.chunk_seconds),
                            overlap_s=1.0, on_progress=on_progress, check_cancel=check_cancel)
        return out


class HybridSeparator:
    """Opt-in best-quality mode: htdemucs for the voice, MRX for music vs effects in the rest.

    On AudioLayer Bench htdemucs extracts dialogue from music 3–8 dB better than MRX, while MRX splits
    music from effects far better than any time-weighted heuristic. The htdemucs weights have no clear
    licence (see docs/MODELS.md), so this mode is never the default.
    """

    def __init__(self, settings: Settings, engine: str = "onnx"):
        self.settings = settings
        self.engine = engine
        self.mrx = MrxSeparator(settings, engine)
        if engine == "torch":
            from .demucs_sep import DemucsSeparator

            self.voice_sep: Any = DemucsSeparator(settings)
        else:
            from .demucs_onnx import DemucsOnnxSeparator

            self.voice_sep = DemucsOnnxSeparator(settings)
        self.name = f"hybrid ({self.voice_sep.name} voice + {self.mrx.name} music/effects)"
        self.license = f"{self.voice_sep.license}; {self.mrx.license}"

    def separate(self, master: Path, out_dir: Path, on_progress: ProgressFn | None = None,
                 check_cancel: CancelFn | None = None) -> dict[str, Path]:
        def sub(lo: float, hi: float) -> ProgressFn | None:
            return (lambda f: on_progress(lo + (hi - lo) * f)) if on_progress else None

        two = self.voice_sep.separate(master, out_dir, on_progress=sub(0.0, 0.6), check_cancel=check_cancel)
        acc_dir = out_dir / "mrx"
        acc_dir.mkdir(parents=True, exist_ok=True)
        three = self.mrx.separate(two["accompaniment"], acc_dir, on_progress=sub(0.6, 1.0), check_cancel=check_cancel)
        # MRX on the accompaniment: its "speech" output is voice htdemucs left behind; keep it with the effects
        # side of the split (it is re-labelled by the classifier), so vocals + music + sfx == master exactly.
        music = out_dir / "music.wav"
        sfx = out_dir / "sfx.wav"
        shutil.move(str(three["music"]), music)
        sr, ch, n = aio.info(two["accompaniment"])
        with aio.open_writer(sfx, sr, ch) as w:
            for s0 in range(0, n, sr * 30):
                s1 = min(n, s0 + sr * 30)
                w.write(aio.read_range(two["accompaniment"], s0, s1) - aio.read_range(music, s0, s1))
        return {"vocals": two["vocals"], "accompaniment": two["accompaniment"], "music": music, "sfx": sfx}
