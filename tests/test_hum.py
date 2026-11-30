import numpy as np

from audiolayer.audio.quality import mains_hum

SR = 48000


def _notes(seconds: float, freqs: list[float], rng: np.random.Generator) -> np.ndarray:
    """A bass line: each note lasts 1.5 s, so no single pitch is steady through the clip."""
    n = int(SR * seconds)
    t = np.arange(n) / SR
    out = np.zeros(n)
    step = int(1.5 * SR)
    for i, f in enumerate(freqs * (n // (step * len(freqs)) + 1)):
        a, b = i * step, min(n, (i + 1) * step)
        if a >= n:
            break
        env = np.hanning(b - a)
        out[a:b] += 0.2 * env * (np.sin(2 * np.pi * f * t[a:b]) + 0.4 * np.sin(2 * np.pi * 2 * f * t[a:b]))
    return out + 0.003 * rng.standard_normal(n)


def _hum(seconds: float, f0: float, level: float) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return level * sum(a * np.sin(2 * np.pi * f0 * k * t) for k, a in ((1, 1.0), (2, 0.5), (3, 0.3)))


def test_bass_notes_near_mains_multiples_are_not_hum():
    rng = np.random.default_rng(1)
    # G2 98.0, G#1 51.9, B1 61.7, G3 196.0, D3 146.8 — all within 2–4 Hz of a 50/60 Hz multiple
    assert mains_hum(_notes(20, [98.0, 51.91, 61.74, 196.0, 146.83], rng), SR) is None


def test_quiet_steady_hum_under_music_is_found():
    rng = np.random.default_rng(2)
    x = _notes(20, [98.0, 110.0, 123.47, 146.83], rng) + _hum(20, 60.0, 0.004)  # ≈ −50 dB hum
    got = mains_hum(x, SR)
    assert got is not None and got[0] == 60.0


def test_hum_alone():
    got = mains_hum(_hum(10, 50.0, 0.01) + 0.001 * np.random.default_rng(3).standard_normal(SR * 10), SR)
    assert got is not None and got[0] == 50.0
