# AudioLayer Bench

A reproducible benchmark for what AudioLayer actually does: find dialogue, music, effects and noise in
short AI-video-style clips, and remove what the user asks for without hurting the rest.

Every scene is built from openly licensed recordings with **known ground-truth stems**, so separation and
removal can be scored exactly, and every sound's start/end is labelled, so detection can be scored too.

```bash
pip install -e ".[cloud,dev]"            # or ".[ml,dev]" for the PyTorch engine
audiolayer models download
python -m bench.run --engine onnx         # builds the scenes on first run (~600 MB download), ≈ 30 min on 2 CPUs
python -m bench.run --engine onnx --subset ci --tag ci    # one scene per type (7 scenes)
python -m bench.check bench/results/ci.json               # regression gate used by CI
```

Results land in `bench/results/<tag>.json` (every number, every scene) and `<tag>.md` (summary).
Current numbers: [`docs/BENCHMARK.md`](../docs/BENCHMARK.md).

## Scenes (`alb-v2`, seed 1234 → 24 scenes, 10–20 s each)

| Type | Count | What's in it | What it tests |
|---|---|---|---|
| `talk_bgm` | 5 | dialogue + background music 8–16 dB under it | the main complaint: music under speech |
| `talk_bgm_sfx` | 5 | + 1–3 effects (footsteps, door, glass, dog, thunder…) | music vs effects |
| `talk_amb_sfx` | 3 | dialogue + ambience bed (rain, wind, traffic…) + effects, **no music** | false music detections |
| `amb_sfx` | 3 | ambience + effects only | no dialogue, no music |
| `music_fg` | 3 | foreground music, no dialogue (± one effect) | BGM vs foreground music |
| `talk_noisy` | 3 | dialogue + hiss and/or 50/60 Hz hum (± music) | noise removal without eating speech |
| `gibberish` | 2 | 3 utterances, one time-reversed (unintelligible) + music | the gibberish flag |

Dialogue alternates Indonesian and English; recordings that carry mains hum are skipped (v2 — in v1,
15 of the first 24 Indonesian ones did, which made hum removal look like damage). Levels: dialogue −25…−21 dB RMS; music, effects and noise
relative to it; the mixture is peak-normalised to −1 dBFS with the same gain on every stem, so
`mixture = Σ stems` exactly.

## Metrics

* **Removal** (`remove_music`, `dialogue_only`, `music_and_effects`, `remove_noise`, `remove_sfx`): the
  exported mix — the file a user downloads — against the sum of the true stems that should remain.
  SI-SDR in dB and **SI-SDRi**, the improvement over exporting the untouched mix. "No-harm" is the same
  score on scenes where there was nothing to remove (it should stay high).
* **Streams**: AudioLayer's internal voice / music / fx / noise streams against the true stems.
* **Detection**: 1-second segment-based precision / recall / F1 per category (DCASE style), micro-averaged.
* **Gibberish**: how many time-reversed utterances get the `unintelligible` flag, and how many normal
  utterances get it wrongly.
* **Speed**: analysis time ÷ audio duration on the machine that ran it.

## Sources and licences (downloaded on demand, never committed)

* Dialogue — [FLEURS](https://huggingface.co/datasets/google/fleurs) `id_id` and `en_us` test splits, CC BY 4.0.
* Effects — [FSD50K](https://zenodo.org/records/4060432) eval clips, **only CC0 / CC BY** (no NC, no Sampling+),
  never clips also labelled speech, singing or music.
* Music — 19 tracks by Kevin MacLeod ([incompetech.com](https://incompetech.com)), CC BY 4.0.

Each build writes `ATTRIBUTION.md` next to the scenes with the credit line of every file used. The cache
lives in `~/.cache/audiolayer-bench` (override with `AUDIOLAYER_BENCH_CACHE`).

## Limits — read before quoting numbers

* The scenes are **synthetic mixes of real recordings**, shaped like AI-video audio; they are not clips
  from Veo/Sora/Kling. Generated audio has its own artefacts (codec smearing, band-limiting, odd reverb)
  that this set does not reproduce. Treat the numbers as a regression and comparison tool; add real,
  hand-labelled clips when available.
* FLEURS speech is 16 kHz read speech; music is instrumental only (no songs with vocals yet).
* 24 scenes is small: differences under ~1 dB or ~0.05 F1 are within noise.
