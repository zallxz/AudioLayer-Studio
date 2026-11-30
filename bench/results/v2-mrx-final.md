## v2-mrx-final

alb-v2/seed1234 · 24 scenes (0 failed) · engine `torch` · panns-cnn14-sed · mrx-cocktail-fork · faster-whisper · x86_64 · 2 CPU · analysis 0.53× real time

**Removal (exported mix vs. what should remain)** — SI-SDR dB, higher is better; SI-SDRi = gain over doing nothing

| preset | scenes | SI-SDR | SI-SDRi | no-harm SI-SDR (nothing to remove) |
|---|---|---|---|---|
| `remove_music` | 16 | 13.13 | 5.90 | 26.93 (n=7) |
| `dialogue_only` | 18 | 13.04 | 3.87 | — (n=0) |
| `music_and_effects` | 18 | 3.10 | 12.25 | 52.41 (n=6) |
| `remove_noise` | 3 | 25.74 | 4.53 | 75.30 (n=21) |
| `remove_sfx` | 10 | 12.97 | 3.77 | 18.91 (n=11) |

**Streams** (internal voice / music / fx / noise vs. true stems)

| stream | scenes | SI-SDR | SI-SDRi |
|---|---|---|---|
| voice | 18 | 13.04 | 3.87 |
| music | 16 | 4.94 | 12.14 |
| fx | 10 | 2.66 | 11.79 |
| noise | 3 | 3.59 | 24.61 |

**Detection** (1 s segments, micro-averaged)

| category | precision | recall | F1 |
|---|---|---|---|
| dialogue | 0.98 | 0.92 | 0.95 |
| bgm | 0.78 | 0.73 | 0.75 |
| music | 1.00 | 0.09 | 0.16 |
| music_any | 0.99 | 0.77 | 0.87 |
| sfx | 0.77 | 0.68 | 0.72 |
| noise | 0.61 | 1.00 | 0.76 |

**SI-SDRi by scene type** (dB)

| type | remove_music | dialogue_only | remove_noise | remove_sfx |
|---|---|---|---|---|
| amb_sfx | — | — | — | — |
| gibberish | 4.48 | 1.53 | — | — |
| music_fg | 10.95 | — | — | -3.38 |
| talk_amb_sfx | — | 5.66 | — | 6.02 |
| talk_bgm | 5.01 | 4.00 | — | — |
| talk_bgm_sfx | 5.61 | 6.73 | — | 5.28 |
| talk_noisy | 5.23 | -1.37 | 4.53 | — |

**Gibberish flag** (per utterance): caught 2/2 reversed utterances, false flags 2/22 normal ones
