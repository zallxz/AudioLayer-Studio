# Changelog

## Unreleased

### Changed
- **PyPI project links**: `pyproject.toml` now declares `[project.urls]` (homepage, repository, issues,
  changelog, documentation). The PyPI page shows no project links for 0.3.1; they appear from the next release.

## v0.3.1 — 2026-12-15

### Added
- **MCP tool `export_editor_timeline`**: writes the FCPXML and OpenTimelineIO marker timelines plus one EDL
  cut list per category from Claude. The `timeline` export item was only reachable from the CLI, the REST
  API and the web app before. The MCP server now exposes 18 tools locally (19 with `create_upload_url` in
  remote mode).

### Fixed
- **FCPXML export now validates against Apple's FCPXML 1.9 DTD** (checked with the DTD and with
  OpenTimelineIO's `fcpx_xml` adapter). The media file moved from an `src` attribute on `<asset>` — which
  the DTD does not declare — into a `<media-rep kind="original-media">` child; the audio rate and layout
  moved from `<format>`, where those attributes are not allowed, to `<sequence>` as `audioRate="48k"` and
  `audioLayout="stereo"`; `<asset>` now declares `hasAudio="1"`. Final Cut Pro rejects the previous form.
  Set `AUDIOLAYER_FCPXML_DTD` to Apple's DTD to run the grammar check in the test suite.
- **Version reporting**: `audiolayer --version`, the MCP `serverInfo` and the FastAPI app read the installed
  distribution version instead of a hard-coded `0.2.0`, which had drifted behind `pyproject.toml`.

## v0.3.0 — 2026-12-15

### Added
- **Manual segment editing** in the web app, REST API and MCP (`add_audio_segment`, `split_audio_segment`,
  `merge_audio_segments`, `delete_audio_segment`): Shift+drag on a timeline lane adds a segment, plus split
  at the playhead, merge with the next segment and delete. Hand-drawn segments take the stream where they
  overlap detected ones; every edit is undoable and re-renders the stems. `POST /api/projects/{id}/reset`
  now also drops hand-drawn segments.
- **Editor timelines in exports** (new `timeline` export item, on by default in `audiolayer clean`):
  `*_markers.fcpxml`, `*_markers.otio` (the cleaned mix as one clip with a marker per segment) and
  `*_cuts_<category>.edl` cut lists.
- **Batch processing**: `audiolayer batch clips/ --preset remove_music --out cleaned/` runs a folder with
  one model load, skips finished files with `--skip-existing`, keeps going after a bad file and writes
  `batch_report.json`. `POST /api/batch` does the same for projects already in the workspace, and the web
  app has a Batch dialog plus multi-file upload.
- **Release workflow** (`.github/workflows/release.yml`): a `v*` tag builds the sdist and wheel, publishes
  `audiolayer-studio` to PyPI with trusted publishing and attaches the files to the GitHub release.

## v0.2.0 — 2026-11-30

Measured on [AudioLayer Bench](bench/README.md) `alb-v2` (24 scenes with ground-truth stems); full tables in
[docs/BENCHMARK.md](docs/BENCHMARK.md).

| | v0.1 | v0.2 |
|---|---|---|
| `remove_noise` (SI-SDRi) | +0.27 dB | **+4.53 dB** |
| `remove_sfx` | +2.40 dB | **+3.77 dB** |
| `music_and_effects` (dub track) | +11.90 dB | **+12.25 dB** |
| `remove_music` | **+6.61 dB** | +5.90 dB (hybrid: +7.55 dB) |
| Effects detection F1 | 0.34 | **0.72** |
| Noise detection F1 | 0.32 | **0.76** |
| Analysis time ÷ clip length (PyTorch, 2 vCPU) | 1.67× | **0.53×** |
| Peak RAM, 19 s clip, cloud engine | > 6 GB (killed) | **≈ 1.7 GB** |
| Commercial use of the default weights | unclear | **yes** |

### Changed
- **Separation:** MERL MRX (MIT) splits dialogue, music and effects in one pass and is the default. Stems are
  re-split from the mixture with soft masks, so they sum to the input. The previous htdemucs voice model is still
  available as the opt-in `AUDIOLAYER_SEPARATOR=hybrid` (cleaner dialogue under music, slower, weights without a
  clear licence).
- **Noise removal:** mains hum is cancelled (least-squares fit of 50/60 Hz and harmonics) and hiss is reduced
  with a Wiener filter, on the master before separation. This replaces notch filters and spectral gating, which
  cut voice harmonics and distorted speech. `noisereduce` is no longer a dependency.
- **Effects detection** runs on the MRX effects stem with level evidence.
- **Default models allow commercial use:** MRX (MIT), Whisper (MIT), PANNs (CC BY 4.0, credit required).
  `audiolayer doctor` prints licence warnings for optional models.
- Model downloads: ≈575 MB with PyTorch, ≈370 MB for the torch-free cloud engine.
- Skill: MRX, new timings, frame check for uncertain music, hybrid offered only after a commercial-use check.

### Added
- AudioLayer Bench (`bench/`): scene builder from openly licensed recordings, metrics, runner and a regression
  gate that runs in CI on pull requests that touch audio code, and weekly.
- Export loudness guard: no loudness boost when only noise is left, boosts capped at +12 dB.

### Fixed
- Clips longer than one processing chunk (30 s) crashed.
- The cloud engine could be killed for running out of memory (> 6 GB for a 19 s clip).
- Hum was detected in low-frequency music, which then had notches cut into it (noise detection precision
  0.22 → 0.61).
- A "job already running" error could appear right after a job had finished.
- Issue messages still named the old notch-filter and spectral-gating chain.

## v0.1.0 — 2026-11-17

First release: detection of dialogue, background music, songs, sound effects and noise; separation; removal
presets; loudness normalisation; stem and video export; web UI; CLI; MCP server; Claude skill with a torch-free
cloud mode.
