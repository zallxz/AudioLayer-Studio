# AudioLayer Studio — model weight mirror

This branch only hosts model weights for AudioLayer's torch-free "cloud" engine (ONNX Runtime +
CTranslate2), so it can run in sandboxes that can reach GitHub but not Hugging Face / Zenodo.
Files are split into ≤45 MB parts; `audiolayer` downloads, joins and verifies them (SHA-256 in
`manifest.json` and in `backend/audiolayer/models/registry.py`). Do not merge this branch.

| File | Model | Original source | License |
|---|---|---|---|
| `panns_cnn14_sed.onnx` | PANNs Cnn14_DecisionLevelMax (Kong et al. 2020), exported to ONNX, fp16-stored weights | https://zenodo.org/record/3987831 · https://github.com/qiuqiangkong/audioset_tagging_cnn | Weights **CC BY 4.0** (code MIT). Credit: “PANNs pretrained models © Kong, Cao, Iqbal, Wang, Wang & Plumbley (2020), CC BY 4.0” |
| `htdemucs_core.onnx` | Demucs v4 htdemucs network (Défossez / Meta AI), exported without STFT, fp16-stored weights | https://github.com/adefossez/demucs | Code MIT; **weights have no clear license** — the author: “The license of the weights is not clear: MusDB contains some data that were only usable for research purpose.” Not cleared for commercial use; scheduled for replacement. |
| `mrx_core.onnx` | MERL MRX (Cocktail Fork) network between its STFTs, `default` checkpoint, exported to ONNX with fp16-stored weights — dialogue / music / effects separation (AudioLayer's default separator) | https://github.com/merlresearch/cocktail-fork-separation | **MIT** (code and checkpoints, © 2023 MERL; see the repo's `.reuse/dep5`). Trained on Divide and Remaster v2, whose source clips carry their own licences. |
| `whisper-base/*` | OpenAI Whisper base, CTranslate2 conversion by SYSTRAN | https://huggingface.co/Systran/faster-whisper-base · https://github.com/openai/whisper | MIT |

Export script: `scripts/export_onnx.py` on the `main` branch.

License notes audited 2026-11-30; see `docs/MODELS.md` → *Licenses and commercial use* on `main`.
