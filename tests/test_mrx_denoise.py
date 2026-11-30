import numpy as np
import soundfile as sf

from audiolayer.audio.quality import NoiseProfile
from audiolayer.separation import denoise, routing
from audiolayer.separation import mrx_sep as ms

SR = 48000


class _ThirdsSession:
    """Fake MRX core: every source gets a third of every resolution's spectrum."""

    def run(self, _outputs, feeds):
        return [np.full((m.shape[0], 3) + m.shape[1:], 1 / 9, dtype=np.float32) for m in feeds.values()]


def test_mrx_front_end_and_consistency(settings, tmp_path, monkeypatch):
    t = np.arange(SR * 3) / SR  # band-limited (resampling 48k→44.1k→48k drops content above 22 kHz)
    x = np.stack([0.1 * np.sin(2 * np.pi * 440 * t) + 0.05 * np.sin(2 * np.pi * 3100 * t),
                  0.08 * np.sin(2 * np.pi * 1200 * t)], 1).astype(np.float32)
    master = tmp_path / "m.wav"
    sf.write(master, x, SR, subtype="FLOAT")
    sep = ms.MrxSeparator(settings, "onnx")
    monkeypatch.setattr(sep, "_onnx", lambda: _ThirdsSession())
    out = sep.separate(master, tmp_path)
    v, m, s, a = (sf.read(out[k])[0] for k in ("vocals", "music", "sfx", "accompaniment"))
    np.testing.assert_allclose(v + m + s, x, atol=1e-5)  # stems sum back to the master exactly
    np.testing.assert_allclose(a, m + s, atol=1e-5)
    # numpy STFT → masks → iSTFT round-trip: speech is a third of the input (resampling error aside)
    assert np.sqrt(np.mean((v - x / 3) ** 2)) < 0.01 * np.sqrt(np.mean(x**2))


def test_dme_routing_keeps_the_sum(tmp_path):
    rng = np.random.default_rng(1)
    parts = {k: (0.1 * rng.standard_normal((SR * 2, 2))).astype(np.float32) for k in ("speech", "music", "sfx", "noise")}
    paths = {}
    for k, v in parts.items():
        paths[k] = tmp_path / f"{k}.wav"
        sf.write(paths[k], v, SR, subtype="FLOAT")
    hop = 0.32
    n = int(2 / hop) + 1
    w = {"w_sing": np.zeros(n), "w_mus": np.ones(n), "overlap": np.zeros(n, bool), "w_event": np.zeros(n)}
    out = routing.build_streams_dme(paths["speech"], paths["music"], paths["sfx"], tmp_path / "s", w, hop,
                                    paths["noise"]) if (tmp_path / "s").mkdir() is None else None
    total = sum(sf.read(out[k])[0] for k in ("voice", "music", "fx", "noise"))
    np.testing.assert_allclose(total, sum(parts.values()), atol=1e-5)


def _speechlike(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Voiced sound whose pitch glides 90 → 220 Hz (its harmonics sweep through 100–300 Hz)."""
    t = np.arange(int(SR * seconds)) / SR
    f0 = 90 + 130 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t))
    ph = 2 * np.pi * np.cumsum(f0) / SR
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 2.1 * t) ** 2
    return 0.1 * env * sum(np.sin(k * ph) / k for k in range(1, 12)) + 0.001 * rng.standard_normal(len(t))


def _snr(est, ref):
    return 10 * np.log10(np.sum(ref**2) / np.sum((est - ref) ** 2))


def test_hum_cancellation_beats_doing_nothing():
    rng = np.random.default_rng(2)
    s = _speechlike(10, rng)
    t = np.arange(len(s)) / SR
    hum = 0.01 * sum(a * np.sin(2 * np.pi * 50 * k * t + k) for k, a in ((1, 1), (2, 0.5), (3, 0.3)))
    x = (s + hum)[:, None]
    f0 = denoise.refine_mains(x[:, 0], SR, 50.0)
    y = denoise.cancel_hum(x, SR, f0)[:, 0]
    assert abs(f0 - 50.0) < 0.02
    assert _snr(y, s) > _snr(x[:, 0], s) + 5  # hum gone, speech harmonics left mostly alone


def test_clean_master_writes_exact_complement(tmp_path):
    rng = np.random.default_rng(3)
    s = _speechlike(6, rng)
    x = np.stack([s, s], 1) + 0.003 * rng.standard_normal((len(s), 2))
    master = tmp_path / "m.wav"
    sf.write(master, x.astype(np.float32), SR, subtype="FLOAT")
    prof = NoiseProfile()
    prof.hiss = True
    denoise.clean_master(master, tmp_path / "c.wav", tmp_path / "n.wav", prof)
    c, n = sf.read(tmp_path / "c.wav")[0], sf.read(tmp_path / "n.wav")[0]
    np.testing.assert_allclose(c + n, sf.read(master)[0], atol=1e-6)
    assert _snr(c[:, 0], s) > _snr(x[:, 0], s)  # the Wiener filter improves SNR on stationary hiss
