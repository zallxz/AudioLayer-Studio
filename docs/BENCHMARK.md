# Benchmark results

Measured with [AudioLayer Bench](../bench/README.md) `alb-v1` (seed 1234): 24 synthetic AI-video-style
scenes, 10–20 s, built from openly licensed recordings with ground-truth stems. Every number below is the
file a user downloads, scored against the truth. Re-run with `python -m bench.run`.

## Baseline — v0.1 (2026-11-30)

Both engines run the same models (PANNs CNN14, htdemucs, Whisper base), so their accuracy matches; the
cloud engine (ONNX, used in Claude's sandbox) is slower on CPU.

| | ONNX (cloud) | PyTorch |
|---|---|---|
| Analysis speed, 2-CPU VM | 1.92 × clip length | 1.19 × clip length |
| Peak RAM, 19 s clip (after the fix below) | 2.9 GB | — |

**Removal** — SI-SDRi in dB (gain over exporting the untouched mix; higher is better)

| Preset | ONNX | PyTorch | Notes |
|---|---|---|---|
| `remove_music` | **+4.50** | +4.40 | +5.8 on dialogue + BGM, only +1.1 when effects are also present |
| `music_and_effects` (dub) | **+8.63** | +8.64 | but the result is still −1.1 dB SI-SDR: dialogue leaks into M&E |
| `remove_sfx` | +2.34 | +2.51 | |
| `dialogue_only` | **−0.21** | −0.22 | **−3.5 on dialogue + BGM, −5.0 on noisy dialogue** (see findings) |
| `remove_noise` | **−4.17** | −4.17 | noise removal currently hurts the clips that have noise |
| No-harm (nothing to remove) | 31–48 dB | 30–48 dB | presets don't damage clips that lack the target |

**Detection** — 1 s segment F1 (precision / recall)

| Category | ONNX | PyTorch |
|---|---|---|
| Dialogue | 0.94 (0.98 / 0.90) | 0.94 (0.98 / 0.91) |
| BGM | 0.82 (0.83 / 0.81) | 0.83 (0.84 / 0.82) |
| Foreground music | 0.52 (1.00 / 0.35) | 0.52 (1.00 / 0.35) |
| Any music | 0.92 | 0.92 |
| Effects (SFX + ambience) | **0.29 (1.00 / 0.17)** | 0.35 (0.84 / 0.22) |
| Noise (hiss / hum / rumble) | **0.25 (0.15 / 0.72)** | 0.25 (0.15 / 0.72) |

Gibberish flag: caught 1 of 2 time-reversed utterances, 0 false flags on 24 normal ones.

Full tables: [`bench/results/baseline-onnx.md`](../bench/results/baseline-onnx.md),
[`bench/results/baseline-torch.md`](../bench/results/baseline-torch.md) (per-scene JSON alongside).

## Findings

1. **Out-of-memory in the cloud engine (fixed).** ONNX Runtime's default memory arena kept every buffer of the
   largest htdemucs run alive: a 19 s clip peaked above 6 GB and was killed on a 7 GB machine — Claude's
   sandbox would fail the same way. Disabling the arena and memory-pattern planning halved the peak
   (bit-identical output, same speed).
2. **False noise detection damages dialogue.** 11 of 13 noise detections were wrong: 8 "mains hum" from bass
   notes or ambience that happen to sit near 50/60 Hz multiples in the long-term spectrum, 3 "rumble" from
   low effects (thunder, traffic, explosions). When noise is then removed (`dialogue_only`, `remove_noise`),
   hum notches at 50–250 Hz cut the fundamental of male voices — which is why `dialogue_only` makes dialogue
   *worse* on exactly the scenes with false hum, and helps (+8 dB) where there was none.
3. **Effects are mostly missed** (recall 0.17–0.22): ambience beds (rain, wind, traffic) are almost never
   labelled, and short effects under music are often absorbed into BGM.
4. **Foreground music is labelled BGM** in 2 of 3 music-only scenes (recall 0.35).
5. **Music/effects separation is the weak link**: removal gains drop from +5.8 to +1.1 dB once effects share
   the scene with music — the REPET-SIM heuristic, not a trained model, splits them.

## Licences (audited the same day)

PANNs weights are **CC BY 4.0** (credit required); htdemucs weights have **no clear license** according to
their author. Details and the replacement plan: [MODELS.md → Licenses and commercial use](MODELS.md#licenses-and-commercial-use).

## Next (ranked by measured impact)

1. Make hum/rumble detection require stationarity across the clip (and spare the voice band) — targets
   findings 2 and the negative `dialogue_only` / `remove_noise` numbers.
2. Replace htdemucs + REPET-SIM with an MIT-licensed dialogue/music/effects model (MERL MRX) — targets
   finding 5, the M&E leakage and the licence gap.
3. Better effects/ambience detection and BGM-vs-foreground role — findings 3 and 4.

Each change is accepted only if this benchmark improves and the CI gate (`bench/thresholds.json`) passes.
