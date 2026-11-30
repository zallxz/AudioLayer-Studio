## v2-mrx-denoise

alb-v2/seed1234 · 24 scenes (0 failed) · engine `torch` · panns-cnn14-sed · mrx-cocktail-fork · faster-whisper · x86_64 · 2 CPU · analysis 0.65× real time

**Removal (exported mix vs. what should remain)** — SI-SDR dB, higher is better; SI-SDRi = gain over doing nothing

| preset | scenes | SI-SDR | SI-SDRi | no-harm SI-SDR (nothing to remove) |
|---|---|---|---|---|
| `remove_music` | 16 | 13.12 | 5.89 | 24.18 (n=7) |
| `dialogue_only` | 18 | 12.64 | 3.47 | — (n=0) |
| `music_and_effects` | 18 | 2.92 | 12.07 | 51.55 (n=6) |
| `remove_noise` | 3 | 25.74 | 4.53 | 75.30 (n=21) |
| `remove_sfx` | 10 | 12.93 | 3.74 | 17.75 (n=11) |

**Streams** (internal voice / music / fx / noise vs. true stems)

| stream | scenes | SI-SDR | SI-SDRi |
|---|---|---|---|
| voice | 18 | 12.64 | 3.47 |
| music | 16 | 4.99 | 12.20 |
| fx | 10 | 2.67 | 11.81 |
| noise | 3 | 3.59 | 24.61 |

**Detection** (1 s segments, micro-averaged)

| category | precision | recall | F1 |
|---|---|---|---|
| dialogue | 0.97 | 0.92 | 0.94 |
| bgm | 0.78 | 0.73 | 0.75 |
| music | 1.00 | 0.09 | 0.16 |
| music_any | 0.99 | 0.77 | 0.87 |
| sfx | 0.92 | 0.23 | 0.37 |
| noise | 0.61 | 1.00 | 0.76 |

**SI-SDRi by scene type** (dB)

| type | remove_music | dialogue_only | remove_noise | remove_sfx |
|---|---|---|---|---|
| amb_sfx | — | — | — | — |
| gibberish | 4.56 | 1.27 | — | — |
| music_fg | 11.04 | — | — | -3.31 |
| talk_amb_sfx | — | 5.24 | — | 5.98 |
| talk_bgm | 4.94 | 3.26 | — | — |
| talk_bgm_sfx | 5.57 | 6.66 | — | 5.21 |
| talk_noisy | 5.25 | -1.79 | 4.53 | — |

**Gibberish flag** (per utterance): caught 2/2 reversed utterances, false flags 2/22 normal ones
