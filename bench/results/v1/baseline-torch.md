## baseline-torch

alb-v1/seed1234 · 24 scenes (0 failed) · engine `torch` · panns-cnn14-sed · demucs-htdemucs · faster-whisper · x86_64 · 2 CPU · analysis 1.19× real time

**Removal (exported mix vs. what should remain)** — SI-SDR dB, higher is better; SI-SDRi = gain over doing nothing

| preset | scenes | SI-SDR | SI-SDRi | no-harm SI-SDR (nothing to remove) |
|---|---|---|---|---|
| `remove_music` | 14 | 13.08 | 4.40 | 30.04 (n=8) |
| `dialogue_only` | 18 | 9.54 | -0.22 | — (n=0) |
| `music_and_effects` | 18 | -1.07 | 8.64 | 29.63 (n=6) |
| `remove_noise` | 3 | 14.19 | -4.17 | 47.79 (n=21) |
| `remove_sfx` | 9 | 10.93 | 2.51 | 33.21 (n=12) |

**Streams** (internal voice / music / fx / noise vs. true stems)

| stream | scenes | SI-SDR | SI-SDRi |
|---|---|---|---|
| voice | 18 | 9.54 | -0.22 |
| music | 14 | 3.94 | 12.69 |
| fx | 9 | -1.68 | 6.68 |
| noise | 3 | -4.43 | 13.58 |

**Detection** (1 s segments, micro-averaged)

| category | precision | recall | F1 |
|---|---|---|---|
| dialogue | 0.98 | 0.91 | 0.94 |
| bgm | 0.84 | 0.82 | 0.83 |
| music | 1.00 | 0.35 | 0.52 |
| music_any | 0.99 | 0.86 | 0.92 |
| sfx | 0.84 | 0.22 | 0.35 |
| noise | 0.15 | 0.72 | 0.25 |

**SI-SDRi by scene type** (dB)

| type | remove_music | dialogue_only | remove_noise | remove_sfx |
|---|---|---|---|---|
| amb_sfx | — | — | — | — |
| gibberish | 6.82 | 7.88 | — | — |
| music_fg | 8.27 | — | — | 0.30 |
| talk_amb_sfx | — | 1.16 | — | 2.58 |
| talk_bgm | 5.82 | -3.53 | — | — |
| talk_bgm_sfx | 1.27 | 1.91 | — | 2.91 |
| talk_noisy | 4.24 | -5.03 | -4.17 | — |

**Gibberish flag** (per utterance): caught 1/2 reversed utterances, false flags 0/24 normal ones
