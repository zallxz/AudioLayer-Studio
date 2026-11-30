## v2-before-noisefix

alb-v2/seed1234 · 24 scenes (0 failed) · engine `torch` · panns-cnn14-sed · demucs-htdemucs · faster-whisper · x86_64 · 2 CPU · analysis 1.67× real time

**Removal (exported mix vs. what should remain)** — SI-SDR dB, higher is better; SI-SDRi = gain over doing nothing

| preset | scenes | SI-SDR | SI-SDRi | no-harm SI-SDR (nothing to remove) |
|---|---|---|---|---|
| `remove_music` | 16 | 13.84 | 6.61 | 32.23 (n=7) |
| `dialogue_only` | 18 | 12.93 | 3.76 | — (n=0) |
| `music_and_effects` | 18 | 2.75 | 11.90 | 26.05 (n=6) |
| `remove_noise` | 3 | 21.48 | 0.27 | 61.16 (n=21) |
| `remove_sfx` | 10 | 11.60 | 2.40 | 30.84 (n=11) |

**Streams** (internal voice / music / fx / noise vs. true stems)

| stream | scenes | SI-SDR | SI-SDRi |
|---|---|---|---|
| voice | 18 | 12.93 | 3.76 |
| music | 16 | 5.78 | 12.99 |
| fx | 10 | -4.03 | 5.11 |
| noise | 3 | -1.84 | 19.18 |

**Detection** (1 s segments, micro-averaged)

| category | precision | recall | F1 |
|---|---|---|---|
| dialogue | 0.98 | 0.94 | 0.96 |
| bgm | 0.76 | 0.78 | 0.77 |
| music | — | 0.00 | 0.00 |
| music_any | 0.98 | 0.82 | 0.89 |
| sfx | 1.00 | 0.20 | 0.34 |
| noise | 0.22 | 0.58 | 0.32 |

**SI-SDRi by scene type** (dB)

| type | remove_music | dialogue_only | remove_noise | remove_sfx |
|---|---|---|---|---|
| amb_sfx | — | — | — | — |
| gibberish | 3.91 | 4.01 | — | — |
| music_fg | 17.38 | — | — | -0.07 |
| talk_amb_sfx | — | 3.83 | — | 3.62 |
| talk_bgm | 8.04 | 4.75 | — | — |
| talk_bgm_sfx | 3.14 | 4.57 | — | 2.66 |
| talk_noisy | 3.61 | 0.50 | 0.27 | — |

**Gibberish flag** (per utterance): caught 2/2 reversed utterances, false flags 2/22 normal ones
