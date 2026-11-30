# alb-v1 results (superseded)

Phase-1 baseline on the first version of the scenes. **Do not compare with v2 numbers.** 15 of the 24
Indonesian FLEURS utterances used for dialogue carried real 50 Hz mains hum, so the "true" dialogue stem
contained hum and AudioLayer was penalised for removing it (e.g. `dialogue_only` looked like −0.2 dB here
and is +3.8 dB for the same code on the clean v2 scenes). v2 skips recordings with mains hum.
