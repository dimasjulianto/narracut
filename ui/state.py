"""
NarraCut Studio — Simplified 4-Step Studio State & Cached Probes
1. Media (Gambar & Suara + Auto-Pilot)
2. Timeline (Whisper GPU & Inspektor)
3. Render & Visual (Preset Configurator & Cinema Player)
4. Ekspor (SRT, CapCut & YouTube)
"""
import os
import json
from datetime import datetime
from typing import Dict, Any, List, Optional

import streamlit as st
from PIL import Image

from engine.system_check import (
    check_ffmpeg,
    check_nvenc,
    check_cuda,
    ensure_directories,
    scan_projects,
    get_project_assets,
    get_project_created_ts,
    SYSTEM_EXCLUDED_DIRS,
)
from engine.transcriber import get_audio_duration, is_transcribe_voice_available

STUDIO_STEPS = [
    (1, "Media", "Gambar, Suara & Auto-Pilot"),
    (2, "Timeline", "Transkripsi GPU & Klip"),
    (3, "Render", "Render App / CapCut"),
    (4, "Ekspor", "SRT, Panduan & Chapters"),
]


@st.cache_resource(show_spinner=False)
def get_hardware_status() -> Dict[str, Any]:
    ensure_directories()
    ffmpeg_ok, ffmpeg_ver = check_ffmpeg()
    nvenc_ok, nvenc_msg = check_nvenc()
    cuda_ok, cuda_msg, cuda_meta = check_cuda()
    return {
        "ffmpeg_ok": ffmpeg_ok,
        "ffmpeg_ver": ffmpeg_ver,
        "nvenc_ok": nvenc_ok,
        "nvenc_msg": nvenc_msg,
        "cuda_ok": cuda_ok,
        "cuda_msg": cuda_msg,
        "cuda_meta": cuda_meta or {},
        "whisper_tool_ok": is_transcribe_voice_available(),
    }


@st.cache_data(show_spinner=False, ttl=300)
def cached_audio_duration(path: str, mtime: float) -> float:
    return get_audio_duration(path)


@st.cache_data(show_spinner=False, ttl=300)
def cached_is_vertical(img_path: str, mtime: float) -> bool:
    try:
        with Image.open(img_path) as im:
            w, h = im.size
            return h > w
    except Exception:
        return False


def get_audio_duration_fast(path: Optional[str]) -> float:
    if not path or not os.path.exists(path):
        return 0.0
    try:
        return cached_audio_duration(os.path.abspath(path), os.path.getmtime(path))
    except Exception:
        return 0.0


def format_gpu_short(raw_name: str) -> str:
    if not raw_name or raw_name == "CPU":
        return "CPU Mode"
    parts = [p.strip() for p in str(raw_name).split(",")]
    model = parts[0].replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").strip()
    if len(parts) > 1:
        digits = "".join(ch for ch in parts[1] if ch.isdigit())
        if digits:
            gb = max(1, round(int(digits) / 1024))
            return f"{model} · {gb} GB"
    return model[:22]


def init_session_state() -> None:
    st.session_state.setdefault("selected_project", None)
    st.session_state.setdefault("studio_step", 1)  # 1..4 inside Studio Workspace
    if st.session_state.get("selected_project") in SYSTEM_EXCLUDED_DIRS:
        st.session_state["selected_project"] = None


def list_user_projects() -> List[str]:
    return scan_projects("assets")


def format_created_date(project_name: str) -> str:
    ts = get_project_created_ts(project_name, "assets")
    if ts <= 0:
        return "—"
    return datetime.fromtimestamp(ts).strftime("%d %b %Y")


def compute_studio_completion(project_name: Optional[str]) -> Dict[int, bool]:
    done = {1: False, 2: False, 3: False, 4: False}
    if not project_name:
        return done
    assets = get_project_assets(project_name, "assets")
    out_dir = os.path.join("output", project_name)
    cache_tr = os.path.join("temp", f"{project_name}_transcript.json")
    out_polos = os.path.join(out_dir, f"{project_name}_polos.mp4")
    out_cine = os.path.join(out_dir, f"{project_name}_cinematic.mp4")
    srt_yt = os.path.join(out_dir, f"{project_name}_youtube_id.srt")
    srt_ad = os.path.join(out_dir, f"{project_name}_capcut_adaptive.srt")

    done[1] = len(assets.get("images", [])) > 0 and bool(assets.get("all_audio"))
    done[2] = os.path.exists(cache_tr)
    cc_receipt = os.path.join("temp", f"{project_name}_capcut_exported.json")
    done[3] = (
        (os.path.exists(out_cine) and os.path.getsize(out_cine) > 0)
        or (os.path.exists(out_polos) and os.path.getsize(out_polos) > 0)
        or os.path.exists(cc_receipt)
    )
    done[4] = os.path.exists(srt_yt) or os.path.exists(srt_ad)
    return done


def load_project_context(selected_project: str, hw: Dict[str, Any]) -> Dict[str, Any]:
    assets = get_project_assets(selected_project, "assets")
    num_images = len(assets["images"])
    vo_file = assets["vo_file"]
    is_multi_bab = assets.get("is_multi_bab", False)
    vo_bab_files = assets.get("vo_bab_files", [])
    audio_dir = assets["audio_dir"]
    all_audio = assets["all_audio"]

    concat_vo_path = os.path.join("temp", f"{selected_project}_vo_concat.wav")
    if is_multi_bab and vo_bab_files:
        vo_dur = sum(get_audio_duration_fast(b["path"]) for b in vo_bab_files)
    elif len(all_audio) > 1 and os.path.exists(concat_vo_path) and os.path.getsize(concat_vo_path) > 0:
        vo_dur = get_audio_duration_fast(concat_vo_path)
    elif len(all_audio) > 1:
        vo_dur = sum(get_audio_duration_fast(os.path.join(audio_dir, f)) for f in all_audio)
    else:
        vo_dur = get_audio_duration_fast(vo_file) if vo_file else 0.0

    is_vertical_project = False
    if assets.get("image_dir") and assets.get("images"):
        sp = os.path.join(assets["image_dir"], assets["images"][0])
        if os.path.exists(sp):
            is_vertical_project = cached_is_vertical(os.path.abspath(sp), os.path.getmtime(sp))

    mins_total = int(vo_dur // 60)
    secs_total = int(vo_dur % 60)
    dur_str = f"{mins_total}m {secs_total:02d}s" if mins_total > 0 else (f"{vo_dur:.1f}s" if vo_dur > 0 else "0s")
    has_vo = bool(vo_file or (is_multi_bab and vo_bab_files) or all_audio)

    output_proj_dir = os.path.join("output", selected_project)
    os.makedirs(output_proj_dir, exist_ok=True)
    output_polos = os.path.join(output_proj_dir, f"{selected_project}_polos.mp4")
    output_cinematic = os.path.join(output_proj_dir, f"{selected_project}_cinematic.mp4")

    srt_capcut_id_path = os.path.join(output_proj_dir, f"{selected_project}_capcut_id.srt")
    srt_youtube_id_path = os.path.join(output_proj_dir, f"{selected_project}_youtube_id.srt")
    srt_adaptive_path = os.path.join(output_proj_dir, f"{selected_project}_capcut_adaptive.srt")
    srt_id_path = os.path.join(output_proj_dir, f"{selected_project}_id.srt")
    cache_transcript = os.path.join("temp", f"{selected_project}_transcript.json")

    has_polos = os.path.exists(output_polos) and os.path.getsize(output_polos) > 0
    has_cinematic = os.path.exists(output_cinematic) and os.path.getsize(output_cinematic) > 0

    bab_boundaries: List[Dict[str, Any]] = []
    if os.path.exists(cache_transcript):
        try:
            with open(cache_transcript, "r", encoding="utf-8") as fbb:
                bab_boundaries = json.load(fbb).get("bab_boundaries", [])
        except Exception:
            pass
    if not bab_boundaries and is_multi_bab and vo_bab_files:
        cum = 0.0
        for b in vo_bab_files:
            bd = get_audio_duration_fast(b["path"])
            bab_boundaries.append(
                {
                    "bab_num": b["bab_num"],
                    "img_start": b["img_start"],
                    "img_end": b["img_end"],
                    "time_start": round(cum, 3),
                    "time_end": round(cum + bd, 3),
                    "filename": b["filename"],
                }
            )
            cum += bd

    audio_order_key = f"audio_order_{selected_project}"

    def get_effective_vo() -> Optional[str]:
        order = st.session_state.get(audio_order_key, list(all_audio))
        cc = os.path.join("temp", f"{selected_project}_vo_concat.wav")
        if is_multi_bab and vo_bab_files:
            return cc if (os.path.exists(cc) and os.path.getsize(cc) > 0) else vo_bab_files[0]["path"]
        if len(order) > 1 and os.path.exists(cc):
            return cc
        return vo_file or (os.path.join(audio_dir, order[0]) if order else None)

    return {
        "project": selected_project,
        "created_str": format_created_date(selected_project),
        "assets": assets,
        "num_images": num_images,
        "vo_file": vo_file,
        "is_multi_bab": is_multi_bab,
        "vo_bab_files": vo_bab_files,
        "audio_dir": audio_dir,
        "all_audio": all_audio,
        "vo_dur": vo_dur,
        "dur_str": dur_str,
        "has_vo": has_vo,
        "is_vertical_project": is_vertical_project,
        "clips_key": f"clips_{selected_project}",
        "audio_order_key": audio_order_key,
        "capcut_key": f"capcut_guide_{selected_project}",
        "output_proj_dir": output_proj_dir,
        "output_polos": output_polos,
        "output_cinematic": output_cinematic,
        "srt_capcut_id_path": srt_capcut_id_path,
        "srt_youtube_id_path": srt_youtube_id_path,
        "srt_adaptive_path": srt_adaptive_path,
        "srt_id_path": srt_id_path,
        "cache_transcript": cache_transcript,
        "has_polos": has_polos,
        "has_cinematic": has_cinematic,
        "has_srt_capcut_id": os.path.exists(srt_capcut_id_path),
        "has_srt_youtube_id": os.path.exists(srt_youtube_id_path),
        "has_srt_adaptive": os.path.exists(srt_adaptive_path),
        "bab_boundaries": bab_boundaries,
        "get_effective_vo": get_effective_vo,
        "hw": hw,
        "step_done": compute_studio_completion(selected_project),
    }
