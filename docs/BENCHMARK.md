# Benchmark results

Measured with [AudioLayer Bench](../bench/README.md) `alb-v2` (seed 1234): 24 synthetic AI-video-style
scenes of 10–20 s, built from openly licensed recordings with ground-truth stems. Every removal number is the
file a user downloads, scored against the truth. Re-run with `python -m bench.run`.

**SI-SDRi** = how many dB closer to the truth the export is than the untouched mix (higher is better).
24 scenes is small: treat differences under ~1 dB or ~0.05 F1 as noise.

## v0.2 (2026-11-30) vs v0.1

All runs: PyTorch engine, 2-vCPU VM, same 24 scenes. The ONNX (cloud) engine gives the same results
(MRX ONNX vs PyTorch agreement 65–75 dB; PANNs 3e-7).

| | v0.1 | **v0.2 default** | v0.2 `hybrid` (opt-in) |
|---|---|---|---|
| Separator | htdemucs + heuristic | **MRX (MIT)** | htdemucs voice + MRX |
| Commercial use of the weights | ✗ unclear | **✓** | ✗ unclear |
| `remove_music` | +6.61 | +5.90 | **+7.55** |
| `dialogue_only` | +3.76 | +3.87 | **+5.02** |
| `music_and_effects` (dub) | +11.90 | +12.25 | **+13.22** |
| `remove_noise` | +0.27 | **+4.53** | **+4.53** |
| `remove_sfx` | +2.40 | **+3.77** | +1.67 |
| Effects detection F1 | 0.34 | **0.72** | (0.37¹) |
| Noise detection F1 | 0.32 | **0.76** | **0.76** |
| Dialogue / any-music detection F1 | 0.96 / 0.89 | 0.95 / 0.87 | 0.95 / 0.91 |
| Analysis time ÷ clip length | 1.67× | **0.53×** | 1.74× |
| Peak RAM, 19 s clip, cloud engine | > 6 GB (killed) | **≈ 1.7 GB** | — |

¹ The hybrid run predates the effects-detection and soft-mask changes; its removal numbers would move a
little up, its detection to the default's level.

Full tables per run: [`bench/results/`](../bench/results/) (`v2-before-noisefix` = v0.1 code,
`v2-mrx-final` = v0.2 default, `v2-hybrid`).

### What changed, and what each change bought (measured)

| Change | Effect on the benchmark |
|---|---|
| ONNX Runtime sessions without memory arena / pattern planning | cloud engine peak RAM > 6 GB → 2.9 GB (htdemucs), bit-identical output. A 19 s clip used to be killed on a 7 GB machine. |
| Hum detection on the floor spectrum, exact 50/60 Hz multiples, steady through the clip | noise detection F1 0.32 → 0.76 (precision 0.22 → 0.61, recall 0.58 → 1.00); fewer false notches → `remove_music` +6.6 → +7.0, `dialogue_only` +3.8 → +4.7 (htdemucs path) |
| Hum **cancellation** + **Wiener** hiss filter instead of notches + spectral gating, run on the master before separation | `remove_noise` −3.9 → **+4.5 dB** on the noisy scenes (notches cut voice harmonics; gating distorted speech) |
| MRX instead of htdemucs + REPET-SIM | effects stream −4.1 → +2.7 dB SI-SDR; `remove_sfx` +2.4 → +3.7; scenes with dialogue + music + effects: `remove_music` +3.3 → +5.6, `dialogue_only` +4.5 → +6.7; 3× faster; licence-clean. **But** dialogue under music only: `dialogue_only` +9.0 → +4.0 (htdemucs is the better voice-vs-music model). |
| Soft-mask re-split of the mixture with MRX's estimates | +0.4 dB dialogue, stems sum to the input by construction |
| Effects classified on the MRX effects stem + level evidence | effects detection F1 0.37 → 0.72 |
| Multi-chunk cross-fade fix (`aio.process_chunked`) | clips longer than one processing chunk (MRX 15 s, htdemucs 30 s) no longer crash |

### Decisions that the numbers overturned

* **MRX `adapted_loudness` checkpoint** looked better on scale-invariant SDR (+0.5 dB music/effects) but its
  stems come out loudness-normalised (+5…+8 dB above the mix; residual louder than the mix). Removal is
  additive, so that breaks exports — the level-correct `default` checkpoint is used.
* **Bandit** (stronger cinematic separator on paper): weights CC BY-NC 4.0, not usable commercially.
* **Ambience-vs-hiss veto** (don't denoise rain/wind): the classifier gives ambience scores ≤ 0.17 on the
  mix; a threshold that fixes the two false "hiss" scenes would be fitted to two examples. Not shipped.
* The **v1 scenes** were flawed: 15 of the first 24 Indonesian FLEURS recordings carry real 50 Hz mains
  hum, so the "clean" dialogue stems contained hum and removing it was scored as damage. v2 skips
  recordings with mains hum; v1 numbers are kept in `bench/results/v1/` only for the record.

## Remaining weak spots (by measured impact)

1. **Dialogue under music** with the default separator (`talk_bgm` `dialogue_only` +4.0 dB vs +9.0 with
   htdemucs). The licence-clean fix would be a better commercially usable voice model; until then
   `hybrid` is offered for non-commercial use.
2. **BGM vs foreground music role**: music-only scenes are mostly labelled BGM (foreground recall 0.09).
   For an instrumental clip without dialogue that label is a judgement call; removal presets remove both.
   The Claude skill now checks video frames for on-screen performers when the role is uncertain.
3. **`remove_sfx` on clips without effects** costs ~19 dB "no-harm" SI-SDR (MRX leaves some music/voice in
   its effects stem).
4. **Steady ambience** (rain, wind) can be detected as hiss (2 of 21 noise-free scenes).
5. **Noisy dialogue**: `dialogue_only` −1.4 dB on the noisy scenes (separation of speech from the remaining
   noise floor), although `remove_noise` itself is +4.5 dB.

## Licences

Default models allow commercial use: MRX (MIT), Whisper (MIT), PANNs (CC BY 4.0 — credit required). The
opt-in `hybrid` / `demucs` modes use htdemucs weights without a clear licence. Details:
[MODELS.md → Licenses and commercial use](MODELS.md#licenses-and-commercial-use).
