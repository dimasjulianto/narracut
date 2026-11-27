import os
import re
import sys
import json
import time
import queue
import shutil
import threading
import subprocess
import unicodedata
from pathlib import Path
from typing import Callable, Optional, List, Dict, Any

import numpy as np

TRANSCRIBE_VOICE_SCRIPT = (
    os.environ.get("NARRACUT_WHISPER_SCRIPT")
    or os.environ.get("NARASICUT_WHISPER_SCRIPT", r"C:\AI\tools\transcribe_voice.py")
)
CUDA12_RUNTIME_DIR = (
    os.environ.get("NARRACUT_CUDA_RUNTIME")
    or os.environ.get("NARASICUT_CUDA_RUNTIME", r"C:\AI\CUDA12_RUNTIME")
)
FFMPEG_RUNTIME_DIR = (
    os.environ.get("NARRACUT_FFMPEG_BIN")
    or os.environ.get("NARASICUT_FFMPEG_BIN", r"C:\AI\FFmpeg\bin")
)
LOCAL_TURBO_MODEL_ID = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"

# Module-level model singleton cache so repeated transcriptions don't reload 1.6 GB weights
_WHISPER_MODEL_CACHE: Dict[tuple, Any] = {}

# Adaptive kinetic caption settings (matching transcribe_voice.py v2.0)
_ADAPTIVE_MAX_GAP = 0.45
_ADAPTIVE_SLOW_WORD = 0.75
_ADAPTIVE_LONG_WORD_CHARS = 13
_ADAPTIVE_MIN_DUR = 0.08
_ADAPTIVE_EMPHASIS = {
    "waduh", "wah", "aduh", "astaga", "yaampun", "wow", "lho", "loh", "duh", "eh", "oh", "ah", "hmm", "hm",
    "whoa", "hey", "wait", "damn", "gosh",
}
_ADAPTIVE_DRAMATIC = {
    "ternyata", "mendadak", "akhirnya", "mustahil", "seketika", "mengejutkan", "berhenti", "bahaya",
    "impossible", "suddenly", "finally", "unbelievable", "unexpectedly", "never", "stop",
}
_STRONG_PUNCT = (".", "!", "?", "…", ";", ":")
_NO_SPACE_BEFORE = set(".,!?;:%)]}»”’")


def is_transcribe_voice_available() -> bool:
    """Return True if the global GPU transcribe_voice.py tool exists."""
    return os.path.isfile(TRANSCRIBE_VOICE_SCRIPT)


def get_audio_duration(audio_path: str) -> float:
    """Get accurate duration of audio file using ffprobe."""
    try:
        cmd = [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", audio_path
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return float(res.stdout.strip())
    except Exception as e:
        print(f"Error ffprobe: {e}")
        return 0.0


def load_audio_data(audio_path: str) -> np.ndarray:
    """
    Decode audio file using FFmpeg into 16kHz mono float32 numpy array.
    Bypasses PyAV version discrepancies and supports all formats (mp3, wav, m4a, etc.).
    """
    cmd = [
        "ffmpeg", "-v", "error", "-i", audio_path,
        "-f", "s16le", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "-"
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    audio_data = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return audio_data


def _register_nvidia_dlls():
    """Register CUDA 12 / FFmpeg runtime & nvidia pip DLL directories on Windows if present."""
    if os.name != "nt":
        return

    extra_dirs = [CUDA12_RUNTIME_DIR, FFMPEG_RUNTIME_DIR]
    for d in extra_dirs:
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except Exception:
                pass
            if d not in os.environ.get("PATH", ""):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")

    for sp in sys.path:
        if "site-packages" in sp and os.path.isdir(sp):
            for sub in ["cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"]:
                bin_dir = os.path.join(sp, "nvidia", sub, "bin")
                if os.path.isdir(bin_dir):
                    try:
                        os.add_dll_directory(bin_dir)
                    except Exception:
                        pass
                    if bin_dir not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


def _resolve_model_identifier(model_size: str) -> tuple[str, bool]:
    """
    Resolve model_size to local HuggingFace snapshot if cached (fast offline load),
    prioritizing mobiuslabsgmbh/faster-whisper-large-v3-turbo for turbo requests.
    Returns (model_id_or_path, local_only_hint).
    """
    norm = (model_size or "large-v3-turbo").strip()
    if norm in ("transcribe-voice-turbo", "large-v3-turbo"):
        turbo_cache = os.path.expanduser(
            "~/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots"
        )
        if os.path.isdir(turbo_cache):
            snaps = [s for s in os.listdir(turbo_cache) if os.path.isdir(os.path.join(turbo_cache, s))]
            if snaps:
                return os.path.join(turbo_cache, snaps[0]), True
        return LOCAL_TURBO_MODEL_ID, False
    return norm, False


def _load_whisper_model(
    model_size: str,
    force_cpu: bool,
    language: Optional[str],
    progress_callback: Optional[Callable[[str, float], None]],
    audio_data_sample: np.ndarray,
):
    """
    Internal helper: load WhisperModel (cached singleton) with CUDA FP16 -> CPU int8 fallback.
    Returns (model, device_used, compute_type_used).
    """
    _register_nvidia_dlls()
    from faster_whisper import WhisperModel

    model_id, prefer_local = _resolve_model_identifier(model_size)

    if not force_cpu:
        cache_key = (model_id, "cuda", "float16")
        if cache_key in _WHISPER_MODEL_CACHE:
            if progress_callback:
                progress_callback(f"Model GPU '{model_size}' siap (dari memori CUDA FP16).", 0.14)
            return _WHISPER_MODEL_CACHE[cache_key], "cuda", "float16"

        try:
            if progress_callback:
                progress_callback(f"Memuat Whisper '{model_size}' di GPU NVIDIA (CUDA float16)...", 0.08)
            try:
                cuda_model = WhisperModel(
                    model_id,
                    device="cuda",
                    compute_type="float16",
                    local_files_only=prefer_local,
                )
            except Exception:
                cuda_model = WhisperModel(model_id, device="cuda", compute_type="float16")

            # Lightweight forward check to confirm cuBLAS/cuDNN works
            test_chunk = audio_data_sample[:min(len(audio_data_sample), 16000)]
            _ = list(cuda_model.transcribe(test_chunk, language=language, word_timestamps=True)[0])
            _WHISPER_MODEL_CACHE[cache_key] = cuda_model
            return cuda_model, "cuda", "float16"
        except Exception as e:
            err_msg = str(e)
            if progress_callback:
                progress_callback(f"CUDA/cuDNN belum siap ({err_msg[:60]}), fallback ke CPU int8...", 0.08)

    cpu_key = (model_id, "cpu", "int8")
    if cpu_key in _WHISPER_MODEL_CACHE:
        return _WHISPER_MODEL_CACHE[cpu_key], "cpu", "int8"

    if progress_callback:
        progress_callback(f"Memuat Whisper '{model_size}' di CPU (int8)...", 0.08)
    try:
        model = WhisperModel(model_id, device="cpu", compute_type="int8", local_files_only=prefer_local)
    except Exception:
        model = WhisperModel(model_id, device="cpu", compute_type="int8")
    _WHISPER_MODEL_CACHE[cpu_key] = model
    return model, "cpu", "int8"


# ---------------------------------------------------------------------------
# Adaptive Kinetic SRT Generator (1-2 Words, Parity with transcribe_voice.py)
# ---------------------------------------------------------------------------

def _format_srt_time(seconds: float) -> str:
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _clean_word_norm(word: str) -> str:
    n = unicodedata.normalize("NFKC", str(word))
    n = re.sub(r"^[^\w]+|[^\w]+$", "", n, flags=re.UNICODE)
    return n.casefold()


def generate_adaptive_capcut_srt_from_words(
    words_list: List[Dict[str, Any]],
    total_duration: float,
    output_srt_path: str,
) -> Optional[str]:
    """
    Generate adaptive kinetic 1-2 word CapCut SRT directly from word timestamps.
    Writes atomically to output_srt_path and returns the path on success.
    """
    if not words_list or not output_srt_path:
        return None

    captions: List[Dict[str, Any]] = []
    cur_group: List[Dict[str, Any]] = []

    def _join_tokens(grp: List[Dict[str, Any]]) -> str:
        res = ""
        for item in grp:
            tok = str(item.get("word", "")).strip()
            if not tok:
                continue
            if not res:
                res = tok
            elif tok[0] in _NO_SPACE_BEFORE:
                res += tok
            else:
                res += " " + tok
        return res.strip()

    def _flush() -> None:
        nonlocal cur_group
        if not cur_group:
            return
        txt = _join_tokens(cur_group)
        if txt:
            captions.append({
                "start": float(cur_group[0].get("start", 0.0)),
                "end": float(cur_group[-1].get("end", 0.0)),
                "text": txt,
            })
        cur_group = []

    for w in words_list:
        tok = str(w.get("word", "")).strip()
        if not tok:
            continue
        cleaned = _clean_word_norm(tok)
        dur = max(0.0, float(w.get("end", 0.0)) - float(w.get("start", 0.0)))
        is_single = (
            cleaned in _ADAPTIVE_EMPHASIS
            or cleaned in _ADAPTIVE_DRAMATIC
            or len(cleaned) >= _ADAPTIVE_LONG_WORD_CHARS
            or dur >= _ADAPTIVE_SLOW_WORD
        )
        if is_single:
            _flush()
            cur_group.append(w)
            _flush()
            continue

        if cur_group:
            gap = float(w.get("start", 0.0)) - float(cur_group[-1].get("end", 0.0))
            if gap > _ADAPTIVE_MAX_GAP:
                _flush()

        cur_group.append(w)
        if len(cur_group) >= 2 or tok.endswith(_STRONG_PUNCT):
            _flush()

    _flush()

    if not captions:
        return None

    captions.sort(key=lambda c: c["start"])
    prev_end = 0.0
    blocks: List[str] = []
    idx = 1
    for cap in captions:
        st_s = max(0.0, cap["start"], prev_end)
        en_s = min(max(total_duration, st_s + _ADAPTIVE_MIN_DUR), cap["end"])
        if en_s <= st_s:
            en_s = st_s + _ADAPTIVE_MIN_DUR
        blocks.append(f"{idx}\n{_format_srt_time(st_s)} --> {_format_srt_time(en_s)}\n{cap['text']}\n")
        prev_end = en_s
        idx += 1

    try:
        os.makedirs(os.path.dirname(os.path.abspath(output_srt_path)), exist_ok=True)
        tmp_path = output_srt_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8-sig") as f:
            f.write("\n".join(blocks))
        os.replace(tmp_path, output_srt_path)
        return output_srt_path
    except Exception as ex:
        print(f"[WARN] Gagal menyimpan adaptive SRT: {ex}")
        return None


# ---------------------------------------------------------------------------
# Cache Validation Helper
# ---------------------------------------------------------------------------

def _get_audio_fingerprint(audio_path: str) -> tuple[str, int, float]:
    abs_p = os.path.abspath(audio_path)
    try:
        st_res = os.stat(abs_p)
        return abs_p, int(st_res.st_size), round(float(st_res.st_mtime), 2)
    except Exception:
        return abs_p, -1, -1.0


def _is_transcript_cache_valid(
    cached_data: dict,
    audio_path: str,
    requested_language: Optional[str],
) -> bool:
    """
    Strictly validate transcript cache against current audio path, size, mtime,
    and requested language so stale transcripts are never reused after audio changes.
    """
    if not isinstance(cached_data, dict) or not cached_data.get("words"):
        return False

    abs_p, cur_size, cur_mtime = _get_audio_fingerprint(audio_path)
    if cached_data.get("audio_file") != abs_p:
        return False

    # If fingerprint metadata exists, enforce strict match
    cached_size = cached_data.get("audio_size")
    if cached_size is not None and cur_size > 0 and int(cached_size) != cur_size:
        return False

    cached_mtime = cached_data.get("audio_mtime")
    if cached_mtime is not None and cur_mtime > 0 and abs(float(cached_mtime) - cur_mtime) > 2.0:
        return False

    req_lang_norm = (requested_language or "auto").strip().lower() or "auto"
    cached_req_lang = cached_data.get("requested_language")
    if cached_req_lang and cached_req_lang != req_lang_norm:
        return False

    return True


# ---------------------------------------------------------------------------
# External Tool Wrapper (Fallback with Unbuffered Pipe + Heartbeat)
# ---------------------------------------------------------------------------

def _convert_tool_json_to_narracut(
    tool_data: dict,
    audio_path: str,
    project_name: str,
    requested_language: Optional[str] = None,
    bab_boundaries: Optional[List[dict]] = None,
    adaptive_srt_path: Optional[str] = None,
    standard_srt_path: Optional[str] = None,
) -> dict:
    """Convert external transcribe_voice.py transcript.json into NarraCut's standard dict format."""
    total_duration = float(tool_data.get("source", {}).get("duration_seconds", 0.0))
    if total_duration <= 0.0:
        total_duration = get_audio_duration(audio_path)

    tr_meta = tool_data.get("transcription", {})
    segments_list: List[dict] = []
    words_list: List[dict] = []

    for seg in tool_data.get("segments", []):
        seg_start = round(float(seg.get("start_seconds", 0.0)), 3)
        seg_end = round(float(seg.get("end_seconds", 0.0)), 3)
        seg_text = str(seg.get("text", "")).strip()
        segments_list.append({
            "start": seg_start,
            "end": seg_end,
            "text": seg_text,
        })

        for w in seg.get("words") or []:
            w_text = str(w.get("text", "")).strip()
            if not w_text:
                continue
            w_start = round(float(w.get("start_seconds", seg_start)), 3)
            w_end = round(float(w.get("end_seconds", seg_end)), 3)
            prob = w.get("probability")
            w_item = {
                "word": w_text,
                "start": w_start,
                "end": w_end,
                "probability": round(float(prob), 3) if prob is not None else 1.0,
            }
            if bab_boundaries:
                for b in bab_boundaries:
                    if b.get("time_start", 0.0) <= w_start <= b.get("time_end", total_duration):
                        w_item["bab_num"] = b.get("bab_num")
                        break
            words_list.append(w_item)

    abs_p, a_size, a_mtime = _get_audio_fingerprint(audio_path)
    result = {
        "project_name": project_name,
        "audio_file": abs_p,
        "audio_size": a_size,
        "audio_mtime": a_mtime,
        "requested_language": (requested_language or "auto").strip().lower() or "auto",
        "duration": round(total_duration, 3),
        "language": tr_meta.get("language", "auto"),
        "model_size": tr_meta.get("model", LOCAL_TURBO_MODEL_ID),
        "device_used": tr_meta.get("device", "cuda"),
        "compute_type_used": tr_meta.get("compute_type", "float16"),
        "engine": "transcribe_voice_v2",
        "bab_boundaries": bab_boundaries or [],
        "words": words_list,
        "segments": segments_list,
        "full_text": tool_data.get("full_text", " ".join(s["text"] for s in segments_list)),
    }
    if adaptive_srt_path and os.path.exists(adaptive_srt_path):
        result["adaptive_srt_path"] = adaptive_srt_path
    if standard_srt_path and os.path.exists(standard_srt_path):
        result["standard_srt_path"] = standard_srt_path
    return result


def transcribe_audio_via_tool(
    audio_path: str,
    project_name: str,
    language: Optional[str] = "id",
    progress_callback: Optional[Callable[[str, float], None]] = None,
    cache_dir: str = "temp",
    bab_boundaries: Optional[List[dict]] = None,
) -> dict:
    """
    External GPU transcription tool wrapper (C:\\AI\\tools\\transcribe_voice.py).
    Runs unbuffered (-u / PYTHONUNBUFFERED=1) with non-blocking reader thread
    and live heartbeat updates so UI never appears frozen.
    """
    if not is_transcribe_voice_available():
        raise FileNotFoundError(f"Tool transkripsi tidak ditemukan: {TRANSCRIBE_VOICE_SCRIPT}")

    abs_audio = str(Path(audio_path).expanduser().resolve())
    audio_dur = get_audio_duration(abs_audio)
    cmd = [sys.executable, "-u", TRANSCRIBE_VOICE_SCRIPT, abs_audio]

    lang_norm = (language or "").strip().lower()
    if lang_norm == "id":
        cmd.extend(["--language", "id"])
    elif lang_norm and lang_norm not in ("en", "auto"):
        cmd.extend(["--language", lang_norm])

    lang_desc = "--language id (Indonesia)" if lang_norm == "id" else "Auto / English"
    if progress_callback:
        progress_callback(f"[GPU Turbo] Menjalankan transcribe_voice.py ({lang_desc})...", 0.10)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )

    line_q: "queue.Queue[Optional[str]]" = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line_q.put(raw_line)
        line_q.put(None)

    t_reader = threading.Thread(target=_reader, daemon=True)
    t_reader.start()

    log_lines: List[str] = []
    pct = 0.12
    in_transcribing = False
    tr_start_ts = time.monotonic()
    # Rough RTX GPU speed estimate (~15x realtime) only for smooth heartbeat during silent subprocess phase
    est_tr_sec = max(8.0, audio_dur / 14.0) if audio_dur > 0 else 30.0
    last_hb_ts = time.monotonic()

    while True:
        try:
            item = line_q.get(timeout=0.5)
        except queue.Empty:
            now = time.monotonic()
            if progress_callback and now - last_hb_ts >= 0.5:
                last_hb_ts = now
                if in_transcribing:
                    el = now - tr_start_ts
                    # Smooth asymptotic progress in [0.45 .. 0.84] while external tool runs
                    hb_pct = min(0.84, 0.45 + 0.39 * (1.0 - np.exp(-el / max(6.0, est_tr_sec * 0.65))))
                    pct = max(pct, float(hb_pct))
                    dur_lbl = f"{audio_dur:.0f}s" if audio_dur > 0 else "audio"
                    progress_callback(
                        f"[GPU Turbo] Mentranskripsi {dur_lbl} di CUDA FP16... ({int(el)}s berjalan)",
                        pct,
                    )
            continue

        if item is None:
            break

        line = item.strip()
        if not line:
            continue
        log_lines.append(line)

        if "CUDA 12 DLL registered" in line:
            pct = max(pct, 0.18)
        elif "CUDA STATUS: READY" in line:
            pct = max(pct, 0.25)
        elif "LOADING MODEL" in line:
            pct = max(pct, 0.32)
        elif "Model berhasil dimuat" in line:
            pct = max(pct, 0.42)
        elif "TRANSCRIPTION" in line and "COMPLETED" not in line:
            pct = max(pct, 0.45)
            in_transcribing = True
            tr_start_ts = time.monotonic()
        elif "Transcription completed" in line:
            in_transcribing = False
            pct = max(pct, 0.88)
        elif "STATUS: SUCCESS" in line:
            pct = max(pct, 0.95)

        if progress_callback and (
            line.startswith("[OK]")
            or line.startswith("[INFO]")
            or line.startswith("GPU:")
            or line.startswith("Bahasa:")
            or line.startswith("Total kata:")
            or "LOADING MODEL" in line
            or "TRANSCRIPTION" in line
            or "STATUS:" in line
        ):
            progress_callback(f"[GPU Turbo] {line}", pct)

    ret_code = proc.wait()
    t_reader.join(timeout=2.0)
    if ret_code != 0:
        tail = "\n".join(log_lines[-12:])
        raise RuntimeError(f"transcribe_voice.py gagal (exit {ret_code}):\n{tail}")

    base_path = Path(abs_audio).with_suffix("")
    tool_json_path = Path(str(base_path) + ".transcript.json")
    tool_srt_path = Path(str(base_path) + ".srt")
    tool_adaptive_srt_path = Path(str(base_path) + ".capcut_adaptive.srt")

    if not tool_json_path.exists():
        raise FileNotFoundError(f"Output JSON tidak ditemukan setelah transkripsi: {tool_json_path}")

    with open(tool_json_path, "r", encoding="utf-8") as f:
        tool_data = json.load(f)

    out_dir = os.path.join("output", project_name)
    os.makedirs(out_dir, exist_ok=True)
    copied_adaptive_srt = str(tool_adaptive_srt_path) if tool_adaptive_srt_path.exists() else None
    if tool_adaptive_srt_path.exists():
        try:
            dst_adaptive = os.path.join(out_dir, f"{project_name}_capcut_adaptive.srt")
            shutil.copy2(tool_adaptive_srt_path, dst_adaptive)
            copied_adaptive_srt = dst_adaptive
        except Exception:
            pass

    result_data = _convert_tool_json_to_narracut(
        tool_data=tool_data,
        audio_path=abs_audio,
        project_name=project_name,
        requested_language=language,
        bab_boundaries=bab_boundaries,
        adaptive_srt_path=copied_adaptive_srt,
        standard_srt_path=str(tool_srt_path) if tool_srt_path.exists() else None,
    )

    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"{project_name}_transcript.json")
    try:
        tmp_cache = cache_file + ".tmp"
        with open(tmp_cache, "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_cache, cache_file)
        if progress_callback:
            progress_callback(
                f"[GPU Turbo] Selesai · {len(result_data['words'])} kata ({result_data['language']}) · CUDA FP16",
                1.0,
            )
    except Exception as e:
        print(f"Error saving transcript cache: {e}")

    return result_data


# ---------------------------------------------------------------------------
# Primary Transcription Entry Point (True Real-Time Per-Segment Progress)
# ---------------------------------------------------------------------------

def transcribe_audio(
    audio_path: str,
    project_name: str,
    model_size: str = "large-v3-turbo",
    language: Optional[str] = "id",
    force_cpu: bool = False,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    cache_dir: str = "temp",
    bab_boundaries: Optional[List[dict]] = None,
    use_external_tool: bool = False,
) -> dict:
    """
    Transcribe audio with faster-whisper CUDA FP16 and emit genuine real-time
    segment-by-segment progress (seconds processed, %, and realtime speed factor).

    - Uses strict cache validation (path + file size + mtime + language).
    - Generates {project}_capcut_adaptive.srt automatically for Shorts/CapCut parity.
    - Supports fallback to external C:\\AI\\tools\\transcribe_voice.py when requested
      or if in-process CUDA initialization fails while the external tool is available.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"{project_name}_transcript.json")

    # 1. Strict cache check
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cached_data = json.load(f)
            if _is_transcript_cache_valid(cached_data, audio_path, language):
                if progress_callback:
                    progress_callback(
                        f"Memuat transkripsi valid dari cache ({len(cached_data.get('words', []))} kata)...",
                        1.0,
                    )
                if bab_boundaries and not cached_data.get("bab_boundaries"):
                    cached_data["bab_boundaries"] = bab_boundaries
                return cached_data
        except Exception as e:
            print(f"Cache transcript tidak valid/usang ({e}), memulai transkripsi baru...")

    # 2. Optional external tool mode (only if explicitly requested)
    if (
        use_external_tool
        and not force_cpu
        and model_size in ("transcribe-voice-turbo", "large-v3-turbo")
        and is_transcribe_voice_available()
    ):
        try:
            return transcribe_audio_via_tool(
                audio_path=audio_path,
                project_name=project_name,
                language=language,
                progress_callback=progress_callback,
                cache_dir=cache_dir,
                bab_boundaries=bab_boundaries,
            )
        except Exception as tool_err:
            if progress_callback:
                progress_callback(
                    f"transcribe_voice.py gagal ({str(tool_err)[:70]}), beralih ke engine internal...",
                    0.08,
                )
            print(f"[WARN] transcribe_voice.py fallback: {tool_err}")

    # 3. Primary Real-Time In-Process faster-whisper CUDA FP16 / CPU int8
    effective_model = "large-v3-turbo" if model_size == "transcribe-voice-turbo" else model_size
    lang_norm = (language or "").strip().lower()
    effective_lang = "id" if lang_norm == "id" else (
        None if lang_norm in ("", "auto", "en") else language
    )

    if progress_callback:
        progress_callback("Mendekode audio ke 16kHz mono (FFmpeg)...", 0.04)

    audio_data = load_audio_data(audio_path)
    total_duration = len(audio_data) / 16000.0

    model, device_used, compute_type_used = _load_whisper_model(
        effective_model, force_cpu, effective_lang, progress_callback, audio_data
    )

    # If user didn't force CPU, in-process CUDA fell back to CPU, and external GPU tool exists,
    # prefer external GPU tool for 15x faster transcription rather than slow CPU!
    if (
        not force_cpu
        and device_used == "cpu"
        and model_size in ("transcribe-voice-turbo", "large-v3-turbo")
        and is_transcribe_voice_available()
    ):
        try:
            if progress_callback:
                progress_callback("Menggunakan GPU Turbo eksternal agar lebih cepat dari CPU...", 0.10)
            return transcribe_audio_via_tool(
                audio_path=audio_path,
                project_name=project_name,
                language=language,
                progress_callback=progress_callback,
                cache_dir=cache_dir,
                bab_boundaries=bab_boundaries,
            )
        except Exception as ex_ext:
            print(f"[WARN] External GPU tool fallback gagal ({ex_ext}), lanjut dengan CPU int8...")

    dev_lbl = "CUDA FP16" if device_used == "cuda" else "CPU int8"
    if progress_callback:
        progress_callback(
            f"Memulai transkripsi {dev_lbl} ({total_duration:.1f}s audio · word timestamps)...",
            0.15,
        )

    tr_start_ts = time.monotonic()
    segments, info = model.transcribe(
        audio_data,
        language=effective_lang,
        word_timestamps=True,
        beam_size=5,
        condition_on_previous_text=True,
        vad_filter=False,
    )

    words_list: List[dict] = []
    segments_list: List[dict] = []
    full_text_parts: List[str] = []

    for seg in segments:
        seg_text = seg.text.strip()
        segments_list.append({
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": seg_text,
        })
        if seg_text:
            full_text_parts.append(seg_text)

        if seg.words:
            for w in seg.words:
                w_txt = w.word.strip()
                if not w_txt:
                    continue
                w_start = round(w.start, 3)
                w_end = round(w.end, 3)
                w_item = {
                    "word": w_txt,
                    "start": w_start,
                    "end": w_end,
                    "probability": round(w.probability, 3) if w.probability is not None else 1.0,
                }
                if bab_boundaries:
                    for b in bab_boundaries:
                        if b.get("time_start", 0.0) <= w_start <= b.get("time_end", total_duration):
                            w_item["bab_num"] = b.get("bab_num")
                            break
                words_list.append(w_item)

        if progress_callback and total_duration > 0:
            frac = min(1.0, max(0.0, seg.end / total_duration))
            current_progress = min(0.95, 0.15 + 0.80 * frac)
            el = max(0.1, time.monotonic() - tr_start_ts)
            speed_x = seg.end / el
            progress_callback(
                f"[{dev_lbl}] {seg.end:.1f}s / {total_duration:.1f}s ({frac * 100:.0f}%) · "
                f"{speed_x:.1f}x · {len(words_list)} kata",
                current_progress,
            )

    full_text = " ".join(full_text_parts)

    # Generate adaptive kinetic SRT to output/<project>/ for CapCut/Shorts parity
    out_dir = os.path.join("output", project_name)
    adaptive_srt_dst = os.path.join(out_dir, f"{project_name}_capcut_adaptive.srt")
    saved_adaptive = generate_adaptive_capcut_srt_from_words(words_list, total_duration, adaptive_srt_dst)

    abs_p, a_size, a_mtime = _get_audio_fingerprint(audio_path)
    result_data = {
        "project_name": project_name,
        "audio_file": abs_p,
        "audio_size": a_size,
        "audio_mtime": a_mtime,
        "requested_language": (language or "auto").strip().lower() or "auto",
        "duration": round(total_duration, 3),
        "language": getattr(info, "language", effective_lang or "auto"),
        "model_size": effective_model,
        "device_used": device_used,
        "compute_type_used": compute_type_used,
        "engine": "faster_whisper_realtime",
        "bab_boundaries": bab_boundaries or [],
        "words": words_list,
        "segments": segments_list,
        "full_text": full_text,
    }
    if saved_adaptive:
        result_data["adaptive_srt_path"] = saved_adaptive

    try:
        tmp_cache = cache_file + ".tmp"
        with open(tmp_cache, "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_cache, cache_file)
        if progress_callback:
            progress_callback(
                f"Transkripsi selesai · {len(words_list)} kata ({result_data['language']}) · {dev_lbl}",
                1.0,
            )
    except Exception as e:
        print(f"Error saving transcript cache: {e}")

    return result_data


def transcribe_multi_bab_audio(
    bab_files: List[dict],
    project_name: str,
    model_size: str = "large-v3-turbo",
    language: Optional[str] = "id",
    force_cpu: bool = False,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    cache_dir: str = "temp",
) -> dict:
    """
    Transcribe each BAB audio independently with real-time per-segment progress,
    then merge word timestamps by offsetting each BAB by cumulative duration.
    """
    os.makedirs(cache_dir, exist_ok=True)
    merged_cache_file = os.path.join(cache_dir, f"{project_name}_transcript.json")

    total_babs = len(bab_files)
    all_words: List[dict] = []
    all_segments: List[dict] = []
    all_full_text_parts: List[str] = []
    bab_boundaries: List[dict] = []
    cumulative_duration = 0.0
    device_used = "cuda"
    compute_type_used = "float16"

    for bab_idx, bab in enumerate(bab_files):
        bab_num = bab["bab_num"]
        bab_path = bab.get("path") or bab.get("vo_audio_path")
        bab_label = f"BAB {bab_num}/{total_babs}"
        frac_start = bab_idx / total_babs
        frac_end = (bab_idx + 1) / total_babs

        def make_bab_progress(label, fs, fe):
            def cb(msg, pct):
                if progress_callback:
                    global_pct = fs + pct * (fe - fs)
                    progress_callback(f"{label}: {msg}", min(global_pct, 0.99))
            return cb

        bab_cb = make_bab_progress(bab_label, frac_start, frac_end)
        bab_data = transcribe_audio(
            audio_path=bab_path,
            project_name=f"{project_name}_bab{bab_num}",
            model_size=model_size,
            language=language,
            force_cpu=force_cpu,
            progress_callback=bab_cb,
            cache_dir=cache_dir,
        )

        device_used = bab_data.get("device_used", device_used)
        compute_type_used = bab_data.get("compute_type_used", compute_type_used)
        bab_duration = float(bab_data.get("duration", 0.0))
        offset = cumulative_duration

        for w in bab_data.get("words", []):
            all_words.append({
                "word": w["word"],
                "start": round(w["start"] + offset, 3),
                "end": round(w["end"] + offset, 3),
                "probability": w.get("probability", 1.0),
                "bab_num": bab_num,
            })

        for seg in bab_data.get("segments", []):
            all_segments.append({
                "start": round(seg["start"] + offset, 3),
                "end": round(seg["end"] + offset, 3),
                "text": seg["text"],
                "bab_num": bab_num,
            })

        all_full_text_parts.append(bab_data.get("full_text", ""))

        bab_boundaries.append({
            "bab_num": bab_num,
            "img_start": bab.get("img_start", 0),
            "img_end": bab.get("img_end", 0),
            "time_start": round(offset, 3),
            "time_end": round(offset + bab_duration, 3),
            "filename": bab.get("filename", os.path.basename(bab_path or "")),
        })

        cumulative_duration += bab_duration

    out_dir = os.path.join("output", project_name)
    adaptive_srt_dst = os.path.join(out_dir, f"{project_name}_capcut_adaptive.srt")
    saved_adaptive = generate_adaptive_capcut_srt_from_words(all_words, cumulative_duration, adaptive_srt_dst)

    merged_dict = {
        "project_name": project_name,
        "is_multi_bab": True,
        "total_babs": total_babs,
        "requested_language": (language or "auto").strip().lower() or "auto",
        "words": all_words,
        "segments": all_segments,
        "full_text": " ".join(all_full_text_parts),
        "duration": round(cumulative_duration, 3),
        "language": language or "auto",
        "model_size": model_size,
        "device_used": device_used,
        "compute_type_used": compute_type_used,
        "bab_boundaries": bab_boundaries,
    }
    if saved_adaptive:
        merged_dict["adaptive_srt_path"] = saved_adaptive

    tmp_merged = merged_cache_file + ".tmp"
    with open(tmp_merged, "w", encoding="utf-8") as f:
        json.dump(merged_dict, f, ensure_ascii=False, indent=2)
    os.replace(tmp_merged, merged_cache_file)

    if progress_callback:
        progress_callback(
            f"Multi-BAB transkripsi selesai: {total_babs} BAB, {cumulative_duration:.1f}s ({len(all_words)} kata)",
            1.0,
        )

    return merged_dict
