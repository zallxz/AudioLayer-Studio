"""Noise removal: rumble high-pass → mains-hum cancellation → stationary-hiss Wiener filter.

It runs on the *master*, before separation, and only for problems the quality analysis measured
(unless forced). What it removes becomes the Noise stream (``noise = master − clean``), and the
separator then works on the cleaner signal, so ``voice + music + fx + noise == master`` still holds.

Why not notch filters and spectral gating (the previous chain)? On AudioLayer Bench both cost more
than they saved: hum notches cut the voice harmonics that sweep through 100–300 Hz and ring for
~0.3 s, and binary spectral gating distorts speech. Here

* hum is **cancelled**: the mains harmonics are stationary sinusoids, so their amplitude and phase are
  fitted by least squares over long (12 s) windows and subtracted — speech harmonics that only pass
  through a mains frequency hardly enter that fit;
* hiss uses a **decision-directed Wiener filter** (Ephraim & Malah 1984) with a per-bin noise floor
  (low percentile over time, so music that never pauses is not mistaken for noise) and a −15 dB gain
  floor (no "musical noise" gating).

Measured on the benchmark's noisy scenes: hum scene 21.3 → 27.0 dB SI-SDR (notches: 9.1), hiss scenes
+3.0 / +5.4 dB (gating: −7.7 / −3.2).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.signal import butter, istft, sosfiltfilt, stft

from ..audio import io as aio
from ..audio.quality import NoiseProfile

HUM_WINDOW_S = 12.0
HUM_HARMONICS = 8
WIENER_NFFT = 2048
WIENER_ALPHA = 0.9
WIENER_FLOOR_DB = -15.0
QUIET_SHARE = 0.1


def refine_mains(x: np.ndarray, sr: int, f0: float, harmonics: int = 5) -> float:
    """Mains frequency to 0.01 Hz: maximise the energy of its first harmonics around the nominal value."""
    t = np.arange(len(x)) / sr
    best, best_f = -1.0, f0
    for f in np.arange(f0 - 0.3, f0 + 0.3001, 0.01):
        e = sum(abs(np.dot(x, np.exp(-2j * np.pi * f * k * t))) ** 2 for k in range(1, harmonics + 1))
        if e > best:
            best, best_f = e, float(f)
    return best_f


def cancel_hum(x: np.ndarray, sr: int, f0: float, t0: float = 0.0, *, window_s: float = HUM_WINDOW_S,
               harmonics: int = HUM_HARMONICS) -> np.ndarray:
    """Subtract stationary mains harmonics from ``x`` (frames × channels); ``t0`` = time of x[0] in seconds."""
    x = np.asarray(x, dtype=np.float64)
    n_total = len(x)
    ks = [k for k in range(1, harmonics + 1) if f0 * k < sr / 2 - 200]
    if not ks or n_total < sr // 2:
        return x
    n = min(int(window_s * sr), n_total)
    starts = [0] if n >= n_total else list(range(-(n // 2), n_total, n // 2))
    win = np.hanning(n + 2)[1:-1] if len(starts) > 1 else np.ones(n)
    est = np.zeros_like(x)
    wsum = np.zeros(n_total)
    for s in starts:
        lo, hi = max(0, s), min(n_total, s + n)
        if hi - lo < sr // 2:
            continue
        t = t0 + np.arange(lo, hi) / sr
        basis = np.concatenate([np.stack([np.cos(2 * np.pi * f0 * k * t), np.sin(2 * np.pi * f0 * k * t)], 1)
                                for k in ks], 1)
        coef, *_ = np.linalg.lstsq(basis, x[lo:hi], rcond=None)
        w = win[lo - s: hi - s] if len(starts) > 1 else win[: hi - lo]
        est[lo:hi] += (basis @ coef) * w[:, None]
        wsum[lo:hi] += w
    return x - est / np.maximum(wsum, 1e-9)[:, None]


def noise_psd(master: Path, sr: int) -> np.ndarray:
    """Stationary noise power per STFT bin, robust to content that never pauses.

    Per frequency bin: the 10th percentile over time of the periodogram smoothed over ~85 ms, divided by
    that percentile's expected value for pure noise (gamma with 2·8 degrees of freedom). Taking whole
    "quietest frames" instead overestimates the floor under continuous music and makes the filter eat it.
    """
    from scipy.ndimage import uniform_filter1d
    from scipy.stats import gamma

    hop = WIENER_NFFT // 4
    powers: list[np.ndarray] = []
    for _, block in aio.iter_blocks(master, sr * 30):
        _, _, z = stft(block.mean(axis=1), fs=sr, nperseg=WIENER_NFFT, noverlap=WIENER_NFFT - hop, window="hann")
        powers.append(np.abs(z) ** 2)
    p = np.concatenate(powers, axis=1)
    smooth = 8
    if p.shape[1] > smooth:
        p = uniform_filter1d(p, smooth, axis=1)
    bias = float(gamma.ppf(QUIET_SHARE, a=smooth) / smooth)
    return np.percentile(p, 100 * QUIET_SHARE, axis=1) / bias + 1e-20


def wiener(x: np.ndarray, sr: int, psd: np.ndarray) -> np.ndarray:
    """Decision-directed Wiener filter, same gain for every channel (frames × channels)."""
    hop = WIENER_NFFT // 4
    _, _, z = stft(x.T, fs=sr, nperseg=WIENER_NFFT, noverlap=WIENER_NFFT - hop, window="hann")  # (C, F, T)
    p = (np.abs(z) ** 2).mean(axis=0)
    gmin = 10 ** (WIENER_FLOOR_DB / 20)
    gain = np.empty_like(p)
    prev = p[:, 0]
    for t in range(p.shape[1]):
        post = p[:, t] / psd
        prio = WIENER_ALPHA * prev / psd + (1 - WIENER_ALPHA) * np.maximum(post - 1, 0)
        g = np.maximum(prio / (1 + prio), gmin)
        gain[:, t] = g
        prev = g**2 * p[:, t]
    _, y = istft(z * gain[None], fs=sr, nperseg=WIENER_NFFT, noverlap=WIENER_NFFT - hop, window="hann")
    y = np.asarray(y).T[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, ((0, len(x) - len(y)), (0, 0)))
    return y


def describe(profile: NoiseProfile, force: bool = False) -> list[str]:
    steps = []
    if profile.rumble or abs(profile.dc_offset) > 0.005 or force:
        steps.append("30 Hz high-pass (rumble/DC)")
    if profile.hum_hz:
        steps.append(f"mains-hum cancellation at {profile.hum_hz:.0f} Hz × 1–{HUM_HARMONICS} (least-squares fit)")
    if profile.hiss or force:
        steps.append("stationary-noise Wiener filter (decision-directed)")
    return steps


def clean_master(master: Path, clean_out: Path, noise_out: Path, profile: NoiseProfile, *, force: bool = False,
                 block_s: float = 60.0, on_progress: Callable[[float], None] | None = None,
                 check_cancel: Callable[[], None] | None = None) -> None:
    """Write ``clean_out`` and ``noise_out = master − clean_out`` (same length, rate and channels)."""
    sr, ch, n = aio.info(master)
    hp = butter(4, 30, btype="highpass", fs=sr, output="sos") if (profile.rumble or abs(profile.dc_offset) > 0.005
                                                                     or force) else None
    f0: float | None = None
    if profile.hum_hz:
        head = aio.read_range(master, 0, min(n, sr * 10)).mean(axis=1)
        f0 = refine_mains(head.astype(np.float64), sr, float(profile.hum_hz))
    psd = noise_psd(master, sr) if (profile.hiss or force) else None
    ctx = int(HUM_WINDOW_S * sr) if f0 else sr  # context so block edges are seamless
    w_clean, w_noise = aio.open_writer(clean_out, sr, ch), aio.open_writer(noise_out, sr, ch)
    block = int(block_s * sr)
    try:
        for s0 in range(0, n, block):
            if check_cancel:
                check_cancel()
            s1 = min(n, s0 + block)
            a, b = max(0, s0 - ctx), min(n, s1 + ctx)
            x = aio.read_range(master, a, b).astype(np.float64)
            y = x
            if hp is not None:
                y = sosfiltfilt(hp, y, axis=0)
            if f0:
                y = cancel_hum(y, sr, f0, t0=a / sr)
            if psd is not None:
                y = wiener(y, sr, psd)
            sl = slice(s0 - a, s1 - a)
            w_clean.write(y[sl].astype(np.float32))
            w_noise.write((x[sl] - y[sl]).astype(np.float32))
            if on_progress:
                on_progress(s1 / n)
    finally:
        w_clean.close()
        w_noise.close()
