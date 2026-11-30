## v2-noisefix

alb-v2/seed1234 · 24 scenes (0 failed) · engine `torch` · panns-cnn14-sed · demucs-htdemucs · faster-whisper · x86_64 · 2 CPU · analysis 1.97× real time

**Removal (exported mix vs. what should remain)** — SI-SDR dB, higher is better; SI-SDRi = gain over doing nothing

| preset | scenes | SI-SDR | SI-SDRi | no-harm SI-SDR (nothing to remove) |
|---|---|---|---|---|
| `remove_music` | 16 | 14.24 | 7.01 | 28.40 (n=7) |
| `dialogue_only` | 18 | 13.82 | 4.65 | — (n=0) |
| `music_and_effects` | 18 | 3.71 | 12.86 | 26.24 (n=6) |
| `remove_noise` | 3 | 17.32 | -3.89 | 74.78 (n=21) |
| `remove_sfx` | 10 | 11.61 | 2.42 | 31.19 (n=11) |

**Streams** (internal voice / music / fx / noise vs. true stems)

| stream | scenes | SI-SDR | SI-SDRi |
|---|---|---|---|
| voice | 18 | 13.82 | 4.65 |
| music | 16 | 6.35 | 13.55 |
| fx | 10 | -4.14 | 5.00 |
| noise | 3 | -5.65 | 15.36 |

**Detection** (1 s segments, micro-averaged)

| category | precision | recall | F1 |
|---|---|---|---|
| dialogue | 0.97 | 0.94 | 0.95 |
| bgm | 0.77 | 0.80 | 0.79 |
| music | — | 0.00 | 0.00 |
| music_any | 0.99 | 0.84 | 0.91 |
| sfx | 0.97 | 0.25 | 0.40 |
| noise | 0.61 | 1.00 | 0.76 |

**SI-SDRi by scene type** (dB)

| type | remove_music | dialogue_only | remove_noise | remove_sfx |
|---|---|---|---|---|
| amb_sfx | — | — | — | — |
| gibberish | 3.90 | 3.98 | — | — |
| music_fg | 17.58 | — | — | -0.07 |
| talk_amb_sfx | — | 3.93 | — | 3.67 |
| talk_bgm | 8.80 | 8.95 | — | — |
| talk_bgm_sfx | 3.32 | 4.51 | — | 2.66 |
| talk_noisy | 4.34 | -1.14 | -3.89 | — |

**Gibberish flag** (per utterance): caught 2/2 reversed utterances, false flags 2/22 normal ones
