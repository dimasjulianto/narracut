<div align="right">

[English](README.md) | **Bahasa Indonesia**

</div>

# NarraCut Studio

**NarraCut Studio** adalah studio produksi video narasi **100% lokal** berbasis Python, Streamlit, **Whisper (`CUDA 12 FP16` / `faster-whisper`)**, dan **FFmpeg (`NVENC` / `libx264`)**. Aplikasi ini mengubah kumpulan gambar ilustrasi/arsip dan rekaman voiceover menjadi video siap tayang (16:9 widescreen maupun 9:16 vertikal) atau **draft timeline native yang dapat diedit langsung di CapCut Desktop**, tanpa ketergantungan API AI berbayar.

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit 1.35+](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-NVENC%20%2F%20CPU-007808?logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

https://github.com/user-attachments/assets/292097d2-97c8-4968-be49-873750d7e19c

---

## Alur Pipeline

```mermaid
flowchart LR
    A["Gambar + Voiceover"] --> B["Timestamp Kata Whisper"]
    B --> C["Viterbi Global Monotonic DP Aligner"]
    C --> D{"Jalur Produksi"}
    D -->|"Jalur A"| E["Render FFmpeg NVENC + Efek Sinematik"]
    D -->|"Jalur B"| F["Draft CapCut Desktop (Schema 360000)"]
    B --> G["NLP Lokal + Ekspor Subtitle"]
```

---

## Fitur Utama

### 1. Transkripsi GPU Lokal
- Terintegrasi dengan skrip Whisper CUDA 12 FP16 eksternal (opsional) serta fallback otomatis ke `faster-whisper` (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`) jika dijalankan di mesin lain tanpa setup eksternal.
- Mendukung bahasa Indonesia (`id`) dan English / Auto-Detect (`en`), penggabungan otomatis audio multi-bab (`concat_bab_audio_files`), validasi cache transkrip ketat (ukuran file, waktu modifikasi, dan bahasa), serta pembuatan caption kinetik adaptif (`_capcut_adaptive.srt`).

### 2. Smart Alignment Engine v2 (Viterbi Global Monotonic DP)
- **Truncation-aware scoring:** Tetap akurat mencocokkan nama file gambar deskriptif yang panjang meskipun terpotong batas panjang karakter Windows.
- **Normalisasi angka bahasa Indonesia:** Menyamakan angka lisan (misalnya `"seribu sembilan ratus lima puluh tiga"`) dan digit (`"1953"`) secara simetris pada nama file dan transkrip.
- **Anti-cursor-poisoning:** Memakai Dynamic Programming monotonik global dengan state `SKIP`, sehingga klip yang tidak terucap di audio tidak menggeser timing klip-klip berikutnya.
- **Timeline tanpa celah & auto-save:** Menjamin cakupan penuh dari `0.0s` hingga akhir audio dengan indikator skor `Match %`, Inspektor Klip manual, dan validasi hash timeline.

### 3. Dua Jalur Produksi
- **Jalur A — Render Langsung di Aplikasi (FFmpeg / NVENC):**
  - Gerakan Ken Burns subpixel bicubic (Hermite smoothstep), worker NVENC paralel dengan `-spatial-aq 1`, transisi `xfade` bebas drift, dan `-movflags +faststart`.
  - Efek pascaproduksi non-destruktif dari master video polos: color grading, 35mm halation, film grain, HDR clarity, anime glow, overlay partikel debu/bara api, dan hardsub ASS dinamis untuk format 9:16.
  - Dilengkapi Pre-Flight Check otomatis (validasi media, timeline, ruang disk), mode 1-Klik Auto-Pilot, dan Studio Presets.
- **Jalur B — Ekspor Native ke CapCut Desktop (v9.x / Schema 360000):**
  - Menghasilkan folder draft CapCut lokal siap edit berisi foto full-bleed tersinkron dengan timestamp Whisper, track audio VO dari `00:00`, dan track subtitle native 1 baris (dengan opsi meniru style dari draft CapCut yang sudah ada).
  - Menyediakan 5 mode keyframe Ken Burns native dengan proteksi anti-arah berulang dan clamp tepi, serta registrasi aman ke `root_meta_info.json` dengan backup otomatis `.narracut.bak`.

### 4. Ekspor Subtitle dan NLP Dokumenter Offline
- Menghasilkan SRT CapCut (1 baris), SRT YouTube (CC), dan SRT Kinetik Adaptif (1–2 kata).
- Menyusun YouTube Chapters proporsional dan Panduan Editing CapCut terjarak bebas kata sambung (dapat diekspor ke Markdown) secara 100% lokal tanpa panggilan API cloud.

---

## Prasyarat

| Kebutuhan | Keterangan |
| --- | --- |
| **Sistem Operasi** | Windows 10 / 11 (fitur penuh), Linux, atau macOS (pipeline inti) |
| **Python** | 3.12 atau lebih baru |
| **FFmpeg & FFprobe** | Terinstal dan tersedia di `PATH` sistem |
| **GPU NVIDIA (Opsional)** | Direkomendasikan untuk transkripsi CUDA dan render `h264_nvenc`; otomatis fallback ke CPU di macOS atau sistem tanpa GPU NVIDIA |

### Catatan Kompatibilitas Platform

| Fitur | Windows | Linux | macOS |
| --- | --- | --- | --- |
| Transkripsi Whisper (`faster-whisper` / CPU / CUDA) | Didukung | Didukung | Didukung (CPU) |
| Smart Alignment v2, render FFmpeg, SRT/ASS, NLP Offline | Didukung | Didukung | Didukung |
| Launcher sekali klik `start.bat` | Didukung | Pakai terminal | Pakai terminal |
| Deteksi otomatis draft CapCut Desktop (`%LOCALAPPDATA%`) | Didukung | Tidak tersedia | Path manual saja |

---

## Instalasi dan Menjalankan

### 1. Instal FFmpeg (jika belum ada di PATH)

- **Windows:** Instal FFmpeg (misalnya via `winget install Gyan.FFmpeg`) lalu buka ulang terminal.
- **macOS:** `brew install ffmpeg`
- **Ubuntu / Debian:** `sudo apt update && sudo apt install -y ffmpeg`

### 2. Clone dan Instal Dependensi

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

### 3. Jalankan Aplikasi

Di Windows, klik dua kali `start.bat` (otomatis mendeteksi `.venv` atau Python sistem), atau jalankan dari terminal di semua OS:

```bash
streamlit run app.py
```

Buka `http://localhost:8501` di browser.

### 4. Variabel Lingkungan Opsional

Jika Anda memakai skrip Whisper GPU eksternal atau direktori runtime CUDA/FFmpeg kustom, atur variabel berikut (jika tidak diatur, NarraCut otomatis memakai `faster-whisper` bawaan dan binary di `PATH`):

| Variabel | Default | Kegunaan |
| --- | --- | --- |
| `NARRACUT_WHISPER_SCRIPT` | `C:\AI\tools\transcribe_voice.py` | Path skrip transkripsi Whisper GPU eksternal |
| `NARRACUT_CUDA_RUNTIME` | `C:\AI\CUDA12_RUNTIME` | Direktori DLL runtime CUDA 12 (Windows) |
| `NARRACUT_FFMPEG_BIN` | `C:\AI\FFmpeg\bin` | Direktori binary `ffmpeg` / `ffprobe` |

---

## Alur Kerja Produksi

1. **Langkah 1 — Media & Auto-Pilot:** Buat proyek baru di Library Proyek, masukkan gambar ke `assets/<proyek>/image/` dan audio VO ke `assets/<proyek>/audio/`. Jalankan Auto-Pilot 1-Klik atau lanjut manual ke Langkah 2.
2. **Langkah 2 — Timeline & Alignment:** Jalankan transkripsi Whisper dan Smart Alignment v2, tinjau klip dengan `Match % < 65%`, lalu sesuaikan timing atau gerakan kamera di Inspektor Klip.
3. **Langkah 3 — Render / Ekspor CapCut:** Render langsung via FFmpeg/NVENC dengan Pre-Flight Check, atau kirim timeline ke CapCut Desktop sebagai draft editable.
4. **Langkah 4 — Ekspor & Publikasi:** Unduh SRT CapCut, SRT YouTube, SRT Kinetik Adaptif, Panduan CapCut Offline, dan YouTube Chapters.

---

## Struktur Proyek

```text
narracut/
├── app.py                     # Entrypoint Streamlit (Library Proyek + 4-Step Studio)
├── start.bat                  # Launcher Windows (deteksi otomatis .venv / Python)
├── requirements.txt           # Dependensi Python
├── LICENSE                    # Lisensi MIT
├── README.md                  # Dokumentasi (English)
├── README.id.md               # Dokumentasi (Bahasa Indonesia)
├── .streamlit/
│   └── config.toml            # Konfigurasi tema & batas ukuran unggahan
├── assets/
│   └── overlays/              # Overlay partikel bawaan (dust_particles.mp4, war_embers.mp4)
├── engine/
│   ├── aligner.py             # Smart Alignment Engine v2 (Viterbi DP + normalisasi angka ID)
│   ├── capcut_exporter.py     # Exporter draft & keyframe native CapCut Desktop v9.x
│   ├── narrative_nlp.py       # NLP Indonesia offline (YouTube Chapters & Panduan CapCut)
│   ├── project_store.py       # Persistensi timeline, hash cache, pre-flight, presets
│   ├── renderer.py            # Ken Burns subpixel + NVENC paralel + pascaproduksi sinematik
│   ├── srt_generator.py       # Generator SRT (CapCut/YouTube), ASS hardsub, dan Chapters
│   ├── system_check.py        # Deteksi FFmpeg/CUDA/NVENC, pemindaian aset, audio concat
│   ├── transcriber.py         # Integrasi Whisper GPU eksternal + fallback faster-whisper
│   └── video_effects.py       # Preset gerakan kamera & filter FFmpeg
├── ui/
│   ├── theme.py               # Sistem desain & injeksi CSS
│   ├── state.py               # Probe hardware ter-cache & manajemen state studio
│   ├── components.py          # Navigasi, header langkah, LiveProgressTracker v2
│   └── views/
│       ├── library.py         # Beranda Library Proyek & pembersihan storage
│       ├── step1_media.py     # Langkah 1: Media & Auto-Pilot
│       ├── step2_timeline.py  # Langkah 2: Transkripsi, Alignment & Inspektor Klip
│       ├── step3_render.py    # Langkah 3: Render FFmpeg/NVENC & Ekspor CapCut
│       └── step4_export.py    # Langkah 4: Subtitle, Panduan CapCut & YouTube Chapters
└── tests/
    └── test_aligner_v2.py     # Unit test (aligner, hash cache, progress tracker)
```

---

## Menjalankan Pengujian

```powershell
python -m unittest discover -s tests -v
```

---

## Privasi Konten Lokal

`.gitignore` mengecualikan `assets/<proyek>/`, `output/`, `temp/`, `.env`, `.streamlit/secrets.toml`, dan `presets.json`. Anda dapat menjalankan `start.bat` langsung di folder repositori `narracut` untuk produksi konten harian tanpa membuat file media atau hasil render ikut terlacak Git. Hanya dua file overlay bawaan di `assets/overlays/` yang disertakan dalam repositori.

---

## Lisensi

Dirilis di bawah [Lisensi MIT](LICENSE).
