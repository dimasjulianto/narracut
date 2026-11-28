<div align="right">

**English** | [Bahasa Indonesia](README.id.md)

</div>

# NarraCut Studio

**NarraCut Studio** is a 100% local narration-to-video production studio built with Python, Streamlit, **Whisper (`CUDA 12 FP16` / `faster-whisper`)**, and **FFmpeg (`NVENC` / `libx264`)**. It turns a folder of still illustrations or archival images and voiceover audio into either a finished render (16:9 widescreen or 9:16 vertical) or an **editable native CapCut Desktop draft timeline**, with zero external paid AI API dependencies.

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit 1.35+](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-NVENC%20%2F%20CPU-007808?logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

https://github.com/user-attachments/assets/292097d2-97c8-4968-be49-873750d7e19c

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Images + Voiceover"] --> B["Whisper Word Timestamps"]
    B --> C["Viterbi Global Monotonic DP Aligner"]
    C --> D{"Production Path"}
    D -->|"Path A"| E["FFmpeg NVENC Render + Post FX"]
    D -->|"Path B"| F["CapCut Desktop Draft (Schema 360000)"]
    B --> G["Local NLP + Subtitle Exports"]
```

---

## Key Capabilities

### 1. Local GPU Transcription
- Integrates with an optional external CUDA 12 FP16 Whisper script and automatically falls back to built-in `faster-whisper` (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`) when no external runner is configured.
- Supports Indonesian (`id`) and English / auto-detect (`en`), multi-chapter voiceover concatenation (`concat_bab_audio_files`), strict transcript cache validation (file size, mtime, and requested language), and kinetic adaptive SRT output (`_capcut_adaptive.srt`).

### 2. Smart Alignment Engine v2 (Viterbi Global Monotonic DP)
- **Truncation-aware scoring:** Matches long descriptive image filenames even when truncated by filesystem path limits.
- **Indonesian number normalization:** Normalizes spoken Indonesian number phrases (for example, `"seribu sembilan ratus lima puluh tiga"`) and digits (`"1953"`) symmetrically across filenames and transcripts.
- **Anti-cursor-poisoning:** Uses global monotonic dynamic programming with `SKIP` states so unvoiced or missing clips never shift downstream scene timings.
- **Gapless timeline persistence:** Guarantees contiguous coverage from `0.0s` to end of audio with `Match %` confidence indicators, manual Clip Inspector overrides, and timeline hash reuse checks.

### 3. Dual Production Paths
- **Path A — Direct App Render (FFmpeg / NVENC):**
  - Subpixel bicubic Ken Burns motion (Hermite smoothstep), parallel NVENC workers with `-spatial-aq 1`, drift-free `xfade` transitions, and `-movflags +faststart`.
  - Non-destructive cinematic post-processing from a clean master render: color grading, 35mm halation, film grain, HDR clarity, anime glow, dust/ember particle overlays, and dynamic ASS word-highlighted subtitles for 9:16 vertical videos.
  - Automatic Pre-Flight validation (media, timeline, disk space), 1-click Auto-Pilot mode, and Studio Presets.
- **Path B — Native CapCut Desktop Exporter (v9.x / Schema 360000):**
  - Generates an editable local CapCut draft folder with full-bleed photos synced to Whisper timestamps, voiceover audio from `00:00`, and a native 1-line subtitle track (with optional style cloning from an existing local draft).
  - Includes 5 native Ken Burns keyframe modes with anti-repeat direction guards and boundary clamping, plus safe `root_meta_info.json` registration with automatic `.narracut.bak` backups.

### 4. Offline Exports and Indonesian Documentary NLP
- Generates 1-line CapCut SRT, YouTube CC SRT, and adaptive 1-2 word kinetic SRT.
- Builds proportional YouTube Chapters and a spaced, stopword-filtered CapCut Editing Guide (exportable to Markdown) locally without cloud LLM calls.

---

## Prerequisites

| Requirement | Notes |
| --- | --- |
| **OS** | Windows 10 / 11 (full feature set), Linux, or macOS (core pipeline) |
| **Python** | 3.12 or newer |
| **FFmpeg & FFprobe** | Installed and available on system `PATH` |
| **NVIDIA GPU (Optional)** | Recommended for CUDA transcription and `h264_nvenc` rendering; automatically falls back to CPU on macOS or non-NVIDIA systems |

### Platform Compatibility Notes

| Feature | Windows | Linux | macOS |
| --- | --- | --- | --- |
| Whisper transcription (`faster-whisper` / CPU / CUDA) | Supported | Supported | Supported (CPU) |
| Smart Alignment v2, FFmpeg render, SRT/ASS, Offline NLP | Supported | Supported | Supported |
| `start.bat` one-click launcher | Supported | Use terminal | Use terminal |
| Native CapCut Desktop draft auto-detection (`%LOCALAPPDATA%`) | Supported | Not available | Manual path only |

---

## Installation and Usage

### 1. Install FFmpeg (if not already on PATH)

- **Windows:** Install FFmpeg (for example via `winget install Gyan.FFmpeg`) and restart your terminal.
- **macOS:** `brew install ffmpeg`
- **Ubuntu / Debian:** `sudo apt update && sudo apt install -y ffmpeg`

### 2. Clone and Install Dependencies

**Windows (PowerShell):**

```powershell
git clone https://github.com/dimasjulianto/narracut.git
cd narracut
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS (Bash / Zsh):**

```bash
git clone https://github.com/dimasjulianto/narracut.git
cd narracut
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Launch the Application

On Windows, double-click `start.bat` (auto-detects `.venv` or system Python), or launch from any OS terminal:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### 4. Optional Environment Variables

If you use an external Whisper GPU script or custom local CUDA/FFmpeg directories, set any of the following variables (otherwise NarraCut uses built-in `faster-whisper` and binaries on `PATH`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `NARRACUT_WHISPER_SCRIPT` | `C:\AI\tools\transcribe_voice.py` | External GPU Whisper transcription script path |
| `NARRACUT_CUDA_RUNTIME` | `C:\AI\CUDA12_RUNTIME` | Custom CUDA 12 runtime DLL directory (Windows) |
| `NARRACUT_FFMPEG_BIN` | `C:\AI\FFmpeg\bin` | Custom `ffmpeg` / `ffprobe` binary directory |

---

## Production Workflow

1. **Step 1 — Media & Auto-Pilot:** Create a project from the Project Library, place images in `assets/<project>/image/` and voiceover audio in `assets/<project>/audio/`. Run 1-click Auto-Pilot or proceed step by step.
2. **Step 2 — Timeline & Alignment:** Run Whisper transcription and Smart Alignment v2, review clips with `Match % < 65%`, and adjust timings or motions in the Clip Inspector.
3. **Step 3 — Render / CapCut Export:** Render locally via FFmpeg/NVENC with Pre-Flight checks, or export directly as an editable CapCut Desktop draft.
4. **Step 4 — Export & Publish:** Download CapCut SRT, YouTube SRT, Adaptive Kinetic SRT, offline CapCut Editing Guide, and YouTube Chapters.

---

## Project Structure

```text
narracut/
├── app.py                     # Streamlit entrypoint (Project Library + 4-Step Studio)
├── start.bat                  # Windows launcher (auto-detects .venv / Python)
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT License
├── README.md                  # Documentation (English)
├── README.id.md               # Documentation (Bahasa Indonesia)
├── .streamlit/
│   └── config.toml            # Theme & upload size configuration
├── assets/
│   └── overlays/              # Built-in particle overlays (dust_particles.mp4, war_embers.mp4)
├── engine/
│   ├── aligner.py             # Smart Alignment Engine v2 (Viterbi DP + ID number normalization)
│   ├── capcut_exporter.py     # Native CapCut Desktop v9.x draft & keyframe exporter
│   ├── narrative_nlp.py       # Offline Indonesian NLP (YouTube Chapters & CapCut Guide)
│   ├── project_store.py       # Timeline persistence, cache hashes, pre-flight, presets
│   ├── renderer.py            # Subpixel Ken Burns + parallel NVENC + cinematic post-FX
│   ├── srt_generator.py       # SRT (CapCut/YouTube), ASS hardsub, and chapter wrappers
│   ├── system_check.py        # FFmpeg/CUDA/NVENC probes, asset scanner, audio concat
│   ├── transcriber.py         # External Whisper GPU wrapper + faster-whisper fallback
│   └── video_effects.py       # Camera motion presets & FFmpeg filter builders
├── ui/
│   ├── theme.py               # Design system & CSS injection
│   ├── state.py               # Cached hardware probes & studio state
│   ├── components.py          # Navigation bar, step header, LiveProgressTracker v2
│   └── views/
│       ├── library.py         # Project Library home & storage cleanup
│       ├── step1_media.py     # Step 1: Media & Auto-Pilot
│       ├── step2_timeline.py  # Step 2: Transcription, Alignment & Clip Inspector
│       ├── step3_render.py    # Step 3: FFmpeg/NVENC Render & CapCut Export
│       └── step4_export.py    # Step 4: Subtitles, CapCut Guide & YouTube Chapters
└── tests/
    └── test_aligner_v2.py     # Unit tests (aligner, cache hashes, progress tracker)
```

---

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

---

## Local Content Privacy

`.gitignore` excludes `assets/<project>/`, `output/`, `temp/`, `.env`, `.streamlit/secrets.toml`, and `presets.json`. You can run `start.bat` directly in your cloned `narracut` repository for daily video production without tracking or pushing personal media and rendered files. Only the two built-in overlays under `assets/overlays/` are tracked.

---

## License

Licensed under the [MIT License](LICENSE).
