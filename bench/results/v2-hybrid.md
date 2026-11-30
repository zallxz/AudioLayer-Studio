## v2-hybrid

alb-v2/seed1234 · 24 scenes (0 failed) · engine `torch` · panns-cnn14-sed · hybrid (demucs-htdemucs voice + mrx-cocktail-fork music/effects) · faster-whisper · x86_64 · 2 CPU · analysis 1.74× real time

**Removal (exported mix vs. what should remain)** — SI-SDR dB, higher is better; SI-SDRi = gain over doing nothing

| preset | scenes | SI-SDR | SI-SDRi | no-harm SI-SDR (nothing to remove) |
|---|---|---|---|---|
| `remove_music` | 16 | 14.78 | 7.55 | 34.37 (n=7) |
| `dialogue_only` | 18 | 14.20 | 5.02 | — (n=0) |
| `music_and_effects` | 18 | 4.07 | 13.22 | 27.48 (n=6) |
| `remove_noise` | 3 | 25.74 | 4.53 | 75.30 (n=21) |
| `remove_sfx` | 10 | 10.86 | 1.67 | 19.93 (n=11) |

**Streams** (internal voice / music / fx / noise vs. true stems)

| stream | scenes | SI-SDR | SI-SDRi |
|---|---|---|---|
| voice | 18 | 14.20 | 5.02 |
| music | 16 | 6.39 | 13.59 |
| fx | 10 | -2.79 | 6.35 |
| noise | 3 | 3.59 | 24.61 |

**Detection** (1 s segments, micro-averaged)

| category | precision | recall | F1 |
|---|---|---|---|
| dialogue | 0.97 | 0.93 | 0.95 |
| bgm | 0.78 | 0.80 | 0.79 |
| music | — | 0.00 | 0.00 |
| music_any | 1.00 | 0.84 | 0.91 |
| sfx | 0.81 | 0.24 | 0.37 |
| noise | 0.61 | 1.00 | 0.76 |

**SI-SDRi by scene type** (dB)

| type | remove_music | dialogue_only | remove_noise | remove_sfx |
|---|---|---|---|---|
| amb_sfx | — | — | — | — |
| gibberish | 4.74 | 3.78 | — | — |
| music_fg | 12.22 | — | — | -3.60 |
| talk_amb_sfx | — | 3.78 | — | 3.74 |
| talk_bgm | 8.46 | 8.99 | — | — |
| talk_bgm_sfx | 5.98 | 4.76 | — | 2.53 |
| talk_noisy | 7.32 | 0.92 | 4.53 | — |

**Gibberish flag** (per utterance): caught 2/2 reversed utterances, false flags 2/22 normal ones
