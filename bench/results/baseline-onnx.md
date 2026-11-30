## baseline-onnx

alb-v1/seed1234 · 24 scenes (0 failed) · engine `onnx` · panns-cnn14-sed-onnx · demucs-htdemucs-onnx · faster-whisper · x86_64 · 2 CPU · analysis 1.92× real time

**Removal (exported mix vs. what should remain)** — SI-SDR dB, higher is better; SI-SDRi = gain over doing nothing

| preset | scenes | SI-SDR | SI-SDRi | no-harm SI-SDR (nothing to remove) |
|---|---|---|---|---|
| `remove_music` | 14 | 13.18 | 4.50 | 34.23 (n=8) |
| `dialogue_only` | 18 | 9.55 | -0.21 | — (n=0) |
| `music_and_effects` | 18 | -1.09 | 8.63 | 30.84 (n=6) |
| `remove_noise` | 3 | 14.19 | -4.17 | 47.78 (n=21) |
| `remove_sfx` | 9 | 10.76 | 2.34 | 34.79 (n=12) |

**Streams** (internal voice / music / fx / noise vs. true stems)

| stream | scenes | SI-SDR | SI-SDRi |
|---|---|---|---|
| voice | 18 | 9.55 | -0.21 |
| music | 14 | 4.10 | 12.85 |
| fx | 9 | -1.85 | 6.51 |
| noise | 3 | -4.44 | 13.57 |

**Detection** (1 s segments, micro-averaged)

| category | precision | recall | F1 |
|---|---|---|---|
| dialogue | 0.98 | 0.90 | 0.94 |
| bgm | 0.83 | 0.81 | 0.82 |
| music | 1.00 | 0.35 | 0.52 |
| music_any | 0.99 | 0.85 | 0.92 |
| sfx | 1.00 | 0.17 | 0.29 |
| noise | 0.15 | 0.72 | 0.25 |

**SI-SDRi by scene type** (dB)

| type | remove_music | dialogue_only | remove_noise | remove_sfx |
|---|---|---|---|---|
| amb_sfx | — | — | — | — |
| gibberish | 8.16 | 8.33 | — | — |
| music_fg | 8.23 | — | — | 0.30 |
| talk_amb_sfx | — | 1.21 | — | 2.57 |
| talk_bgm | 5.76 | -3.55 | — | — |
| talk_bgm_sfx | 1.07 | 1.75 | — | 2.61 |
| talk_noisy | 4.33 | -5.00 | -4.17 | — |

**Gibberish flag** (per utterance): caught 1/2 reversed utterances, false flags 0/24 normal ones
