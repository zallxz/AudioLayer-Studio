# Spike: better separation for the two weakest cases

Desk study (no model was run for this note). Licences were read from the repository `LICENSE` files and the
Hugging Face model cards on 2026-12-15; re-check them before shipping a weight file.

## Why

`docs/BENCHMARK.md` lists two quality gaps that dominate user-visible results:

1. **Dialogue under music** with the default separator: `talk_bgm` `dialogue_only` +4.0 dB SI-SDRi with MRX
   versus +9.0 dB with htdemucs, whose weights have no clear licence. The fix is a better
   dialogue/music/effects separator whose weights may be used commercially.
2. **Noisy dialogue**: `dialogue_only` is −1.4 dB on `talk_noisy` scenes (the remaining noise floor leaks into
   the voice stem), although `remove_noise` itself is +4.5 dB. A speech-enhancement model in front of
   separation is the usual remedy.

## Candidates

| Model | Task | Code licence | Weights licence | Source |
|---|---|---|---|---|
| **TIGER-DnR** (ICLR 2025) | dialogue / music / effects, one pass — same output shape as MRX | MIT | Apache-2.0 (model card) | [JusperLee/TIGER](https://github.com/JusperLee/TIGER), [`JusperLee/TIGER-DnR`](https://huggingface.co/JusperLee/TIGER-DnR) |
| TIGER-speech / -small / -tiny | two overlapping voices (speaker separation) | MIT | Apache-2.0 (model cards) | same repo, `JusperLee/TIGER-speech*` |
| **MossFormer2_SE_48K** (ClearerVoice-Studio) | speech enhancement, 48 kHz | Apache-2.0 | Apache-2.0 (model card) | [modelscope/ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio), [`alibabasglab/MossFormer2_SE_48K`](https://huggingface.co/alibabasglab/MossFormer2_SE_48K) |
| Spleeter | vocals / accompaniment | MIT | not stated in the README → treat as unclear | [deezer/spleeter](https://github.com/deezer/spleeter) |
| htdemucs (current opt-in `hybrid`) | vocals / accompaniment | MIT | no clear licence | [facebookresearch/demucs](https://github.com/facebookresearch/demucs) |

Notes:

- TIGER-DnR is the only candidate that replaces MRX directly: same three outputs, a much smaller model
  (the paper reports under 1 M parameters for the speech variant), so it could also help the cloud engine's
  memory and speed. Its training data (EchoSet) has its own terms; they matter only if you retrain.
- MossFormer2_SE_48K does not separate music from dialogue. It removes noise / room sound / non-speech
  content, which is exactly the `talk_noisy` failure. It would run as an extra stage before separation, not
  as a separator.
- Spleeter and htdemucs stay out: the weights' terms are unclear, which is the reason MRX was chosen.

## How to measure (half a day per candidate)

The bench already isolates both cases, so no new dataset is needed.

1. Add the adapter next to `backend/audiolayer/separation/mrx_sep.py` behind an env switch, for example
   `AUDIOLAYER_SEPARATOR=tiger`. Keep MRX as the default until the numbers say otherwise.
2. Run `python -m bench.run --engine torch --tag tiger` and compare `SI-SDRi by scene type` for `talk_bgm`
   (`dialogue_only`, `remove_music`) and `talk_bgm_sfx` against `bench/results/v2-mrx-final.md`.
   Differences under ~1 dB are noise on 24 scenes.
3. For MossFormer2_SE_48K, run it on the master before separation in the `talk_noisy` scenes only, and check
   that `remove_noise` (+4.5 dB) does not regress and that `dialogue_only` moves above 0 dB.
4. Only then export to ONNX for the torch-free engine (the cloud engine needs a second runtime path), and
   check peak RAM on a 19 s clip against the current ≈1.7 GB.

## Cheap wins that need no new model

- `remove_sfx` costs ~19 dB of "no-harm" SI-SDR on clips without effects. A confidence guard (do not remove
  SFX when effects detection is weak) would remove most of that loss.
- Steady ambience (rain, wind) is sometimes detected as hiss. The earlier veto was not shipped because a
  threshold fitted to two scenes overfits; with more ambience scenes in the bench it could be revisited.

## Recommendation

Try **TIGER-DnR** first as an alternative separator measured on `talk_bgm`; it is the one change that could
close the largest gap. In parallel, try **MossFormer2_SE_48K** as a pre-separation enhancement stage for
noisy dialogue. Ship neither as default until the bench numbers beat MRX on the scene types above.
