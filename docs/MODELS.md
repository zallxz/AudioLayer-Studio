# Model research, choices and measured results

## What each task needs

| Task | Chosen | License | Why | Alternatives considered |
|---|---|---|---|---|
| Sound event detection (framewise, multi-label, 527 AudioSet classes) | **PANNs CNN14 DecisionLevelMax** (vendored inference code, weights from Zenodo 3987831) | code MIT · **weights CC BY 4.0** (credit required) | Framewise output (0.32 s) in one pass — fast on CPU, overlap-aware because labels are independent sigmoids. | **AST** (MIT, via `transformers`): better clip accuracy but needs 10 s windows → ~1.5 s CPU per window, too slow for a sliding timeline. **BEATs** / **EfficientAT**: good, extra integration work. **YAMNet**: TensorFlow. |
| Source separation (default) | **MERL MRX** — Multi-Resolution CrossNet, "Cocktail Fork" (`default` checkpoint), dialogue / music / effects in one pass | **MIT** (code and checkpoints, MERL) | The only dialogue/music/effects model we found whose weights allow commercial use. Splits music from effects with a trained model instead of a heuristic; ~3× faster than htdemucs on CPU. The `adapted_loudness` checkpoint scores slightly higher SI-SDR but outputs loudness-normalised stems (+5…+8 dB, residual louder than the mix), which breaks additive removal — rejected after measuring. | **Bandit / Banquet** (DnR, stronger on paper): weights **CC BY-NC 4.0** → not usable commercially. **SAM Audio** (Meta, SAM License, commercial OK): text-prompted, 0.5–3 B parameters, GPU-class. **BS/Mel-RoFormer** vocal models: some weights CC BY-NC-SA, others without a clear licence. |
| Source separation (opt-in `AUDIOLAYER_SEPARATOR=hybrid`) | **htdemucs** for the voice + **MRX** for music vs effects in the accompaniment | htdemucs weights: **no clear licence** | Best dialogue-vs-music quality (htdemucs is 3–8 dB better there), for users who accept the licence risk (e.g. personal, non-commercial). | — |
| Source separation (legacy `AUDIOLAYER_SEPARATOR=demucs`) | htdemucs vocals / accompaniment + classifier-weighted routing and a REPET-SIM mask for effects | as above | Kept for comparison. | — |
| Speech recognition, timestamps, intelligibility | **faster-whisper** (`base` default) | MIT (code + Whisper weights) | CTranslate2 int8 on CPU is fast; VAD built in; log-prob/no-speech/compression-ratio give a gibberish signal. | whisper.cpp, WhisperX (adds alignment, more deps), NeMo Parakeet (strong English, heavier). |
| Noise reduction | 30 Hz high-pass (rumble) + **mains-hum cancellation** (least-squares fit of the 50/60 Hz harmonics over 12 s windows, subtracted) + **decision-directed Wiener filter** for stationary hiss (per-bin noise floor, −15 dB gain floor). Runs on the master before separation; only for measured problems | AudioLayer code + scipy (BSD) | Notches and spectral gating (the previous chain, `noisereduce`) cost more than they removed on the benchmark: notches cut voice harmonics sweeping through 100–300 Hz and ring; binary gating distorts speech. | **DeepFilterNet** (MIT/Apache, speech-only, Rust build), RNNoise. |
| Hum detection | Exact 50/60 Hz multiples (±0.5 Hz, parabolic peak interpolation) on the **floor spectrum** (20th percentile over 0.7 s windows), present in ≥ 70 % of windows | AudioLayer code | The old long-term-spectrum test fired on bass notes near 100/150/200 Hz (G2 = 98 Hz counted as "100 Hz hum"). | — |
| Effects detection | PANNs run **on the MRX effects stem** + level evidence (effects stem within 10 dB of the mix) | — | Effects under music are invisible to a classifier that hears the music; on their own stem they are not. Segment F1 0.37 → 0.72 on the benchmark. | — |
| Fallback (no PyTorch) | DSP heuristic classifier | Apache-2.0 | App still runs; clearly marked low accuracy. | — |

All weights are downloaded on demand (`audiolayer models download`), never committed. PyTorch engine
≈ 575 MB (PANNs 312 MB, MRX 117 MB, Whisper base 145 MB); cloud engine ≈ 370 MB (PANNs ONNX 164 MB,
MRX ONNX 61 MB, Whisper base 145 MB).

## Hardware

Measured on AudioLayer Bench (24 clips of 10–20 s) on a 2-vCPU cloud VM, CPU only, full analysis
including transcription:

| Separator | Analysis time ÷ clip length |
|---|---|
| MRX (default), PyTorch engine | **≈ 0.53×** |
| htdemucs (legacy), PyTorch engine | ≈ 1.7–2.0× |
| htdemucs (legacy), ONNX engine | ≈ 1.9× |

Peak RAM for a 19 s clip with the cloud engine: ≈ 1.7 GB with MRX (2.9 GB with htdemucs after the ONNX
memory fix; > 6 GB before it). Memory is bounded by chunked processing (MRX: 15 s chunks, 1 s cross-fade).

## Measured quality (not assumed)

See [BENCHMARK.md](BENCHMARK.md) — every model choice above was accepted or rejected on those numbers.

## Torch-free "cloud" engine (ONNX Runtime)

`scripts/export_onnx.py` exports PANNs (whole model, waveform in → probabilities out), the MRX network
between its STFTs (`--only mrx --mrx-checkpoint …`; magnitudes at 1024/2048/8192 in, one mask per source
and resolution out) and the htdemucs network. The complex STFT/iSTFT are re-implemented in numpy
(`separation/demucs_onnx.py`, shared by `separation/mrx_sep.py`), since ONNX cannot express them. Weights are stored as float16 and cast to float32 in the graph. Checks run while
building it:

| Check | Result |
|---|---|
| PANNs ONNX (fp32) vs PyTorch, framewise probabilities | max abs diff 3e-7 |
| PANNs ONNX fp16-stored weights vs fp32 | max abs diff 7e-4 (int8 quantisation was tried and rejected: it broke the model) |
| htdemucs ONNX + numpy spectrograms vs PyTorch forward, one 7.8 s segment | 80 dB (vocals), 75–82 dB (drums/other), 50 dB (bass) agreement |
| MRX ONNX (fp16-stored) + numpy spectrograms vs the PyTorch model, 10 s clip | 65 dB (music), 74 dB (speech), 75 dB (effects) agreement; 0.44× real time on 2 CPUs |
| Full pipeline on the demo scene, dialogue SI-SDR improvement | **+7.6 dB** (PyTorch path +6.6 dB) |
| Same scene, BGM / noise improvement | +4.7 dB / +8.4 dB |
| Simulated sandbox: no PyTorch, no system FFmpeg/ffprobe, Hugging Face blocked | full analyze → clean → video export works; 20 s clip ≈ 35 s |

Weights mirror: branch `model-weights` (PANNs 164 MB, MRX 61 MB, htdemucs 91 MB, Whisper base 145 MB;
split into ≤45 MB parts). Licenses: see [Licenses and commercial use](#licenses-and-commercial-use).

## Licenses and commercial use

Audited 2026-11-30 against the primary sources. `audiolayer doctor` and `audiolayer models list` show the
same information.

| Model | Code | Weights | Commercial use |
|---|---|---|---|
| PANNs CNN14 (PyTorch and our ONNX export) | MIT | **CC BY 4.0** ([Zenodo 3987831](https://zenodo.org/records/3987831)) | Yes, **with credit**: “PANNs pretrained models © Kong, Cao, Iqbal, Wang, Wang & Plumbley (2020), CC BY 4.0” |
| Demucs v4 `htdemucs` (PyTorch and our ONNX export) | MIT | **No clear license.** The author's README: “The license of the weights is not clear: MusDB contains some data that were only usable for research purpose.” | **Not cleared.** No longer the default (replaced by MRX); used only when you choose `AUDIOLAYER_SEPARATOR=hybrid` or `demucs`. |
| **MERL MRX** `default` checkpoint (PyTorch and our ONNX export) — default separator | MIT | **MIT** (© 2023 MERL, `.reuse/dep5` in the upstream repo) | **Yes.** Trained on Divide and Remaster v2, whose source clips carry their own (partly non-commercial) licences; the model and checkpoint themselves are MIT. |
| Whisper `base` (faster-whisper / CTranslate2 conversion) | MIT | MIT | Yes |
| scipy, librosa | BSD / ISC | — | Yes |
| FFmpeg via `imageio-ffmpeg` (cloud engine fallback) | BSD-2 wrapper | GPL/LGPL FFmpeg build, downloaded by pip, not redistributed by this repo | Yes (as a separate program) |

The benchmark data (`bench/`) is downloaded on demand and never committed: FLEURS (CC BY 4.0), FSD50K clips
filtered to CC0 / CC BY, and Kevin MacLeod music (CC BY 4.0); every build writes an `ATTRIBUTION.md`.
