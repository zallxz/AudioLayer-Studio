import numpy as np

from bench.metrics import frames, prf, si_sdr, sum_prf


def test_si_sdr_perfect_and_scale_invariant():
    rng = np.random.default_rng(0)
    ref = rng.standard_normal(48000)
    assert si_sdr(ref, ref) > 100
    assert abs(si_sdr(0.3 * ref, ref) - si_sdr(ref, ref)) < 1e-6 or si_sdr(0.3 * ref, ref) > 100
    noisy = ref + 0.1 * rng.standard_normal(48000)
    assert 19 < si_sdr(noisy, ref) < 21  # 10·log10(1/0.01) = 20 dB
    assert np.isnan(si_sdr(ref, np.zeros(48000)))


def test_segment_frames_and_f1():
    ev = [{"category": "dialogue", "start": 0.5, "end": 2.2}, {"category": "bgm", "start": 0, "end": 4}]
    g = frames(ev, {"dialogue"}, 4.0)
    assert g.tolist() == [True, True, True, False]  # 2.0–2.2 overlaps frame 2 by 0.2 s ≥ 0.1 s
    p = frames([{"category": "dialogue", "start": 1.0, "end": 4.0}], {"dialogue"}, 4.0)
    m = prf(g, p)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1) and abs(m["f1"] - 2 / 3) < 1e-9
    tot = sum_prf([m, m])
    assert (tot["tp"], tot["fp"], tot["fn"]) == (4, 2, 2)
