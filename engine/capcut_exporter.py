"""
engine/capcut_exporter.py
=========================
Native CapCut Desktop (v9.x, schema 360000) Mode-1 Project Exporter.
Generates a complete, ready-to-edit local CapCut draft folder with:
- Contiguous full-bleed photo timeline aligned to Whisper timestamps
- 5 distinct Ken Burns keyframe animation modes (Scale + Position + Rotation)
  with anti-repeat direction guards & mathematical zero-black-edge safety clamps
- Synchronized VO audio track from 00:00
- Native single-line CapCut text subtitle track with optional style cloning
- Safe root_meta_info.json registration with automatic backup & non-destructive folder naming
"""
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from engine.srt_generator import build_capcut_srt_from_words


CAPCUT_SCHEMA_VERSION = 360000
CAPCUT_NEW_VERSION = "145.0.0"
CAPCUT_CONFIG_FILE = os.path.join("temp", "capcut_exporter_config.json")

KEN_BURNS_MODES: Dict[str, Dict[str, str]] = {
    "Adaptif Narasi (Rekomendasi)": {
        "key": "adaptive",
        "desc": "Otomatis menyesuaikan emosi narasi: aksi/perang → Push-In kuat, wilayah/peta → Wide Pan/Pull-Out, narasi tokoh → Slow Drift.",
    },
    "Sinematik Dokumenter": {
        "key": "cinematic",
        "desc": "Kombinasi elegan ala dokumenter Netflix: Push-In, Pull-Out, Glide Horizontal, dan Diagonal Drift bergantian tanpa mengulang arah.",
    },
    "Dramatis / Aksi": {
        "key": "dramatic",
        "desc": "Zoom bertenaga dengan 3 titik keyframe (fast-in, slow-settle) dan rotasi mikro ±1.1° untuk ketegangan maksimal.",
    },
    "Handheld Organik": {
        "key": "handheld",
        "desc": "Gerakan kamera hidup dengan 4 titik keyframe halus (camera breathing X/Y & rotasi mikro ±0.4°) sambil zoom perlahan.",
    },
    "Klasik Tenang (Minimalis)": {
        "key": "classic",
        "desc": "Gerakan sangat lembut & stabil (skala tipis 1.00–1.06) agar mata fokus penuh ke narasi dan ilustrasi.",
    },
}

DEFAULT_TEXT_STYLE_SPEC: Dict[str, Any] = {
    "font_path": "",
    "font_id": "",
    "size": 7.0,
    "color": [1.0, 1.0, 1.0],
    "stroke_color": [0.0, 0.0, 0.0],
    "stroke_width": 0.08,
    "shadow_alpha": 0.72,
    "transform_y": -0.80,
    "scale": 1.0,
}


def _uid() -> str:
    return str(uuid.uuid4()).upper()


def _capcut_path(path: str) -> str:
    return os.path.abspath(path).replace("\\", "/")


# ---------------------------------------------------------------------------
# Environment Discovery & Persistent Config
# ---------------------------------------------------------------------------

def get_default_capcut_draft_root() -> str:
    """Return the platform-specific default CapCut Desktop local draft directory."""
    if sys.platform == "darwin":
        return os.path.expanduser("~/Movies/CapCut/User Data/Projects/com.lveditor.draft")
    return os.path.expandvars(r"%LOCALAPPDATA%\CapCut\User Data\Projects\com.lveditor.draft")


def load_capcut_config() -> Dict[str, Any]:
    if os.path.exists(CAPCUT_CONFIG_FILE):
        try:
            with open(CAPCUT_CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {"draft_root": get_default_capcut_draft_root()}


def save_capcut_config(cfg: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(CAPCUT_CONFIG_FILE), exist_ok=True)
    with open(CAPCUT_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def find_capcut_exe() -> Optional[str]:
    if os.name != "nt":
        return None
    base = os.path.expandvars(r"%LOCALAPPDATA%\CapCut\Apps")
    direct = os.path.join(base, "CapCut.exe")
    if os.path.isfile(direct):
        return direct
    if os.path.isdir(base):
        subs = sorted(
            [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))],
            reverse=True,
        )
        for s in subs:
            cand = os.path.join(base, s, "CapCut.exe")
            if os.path.isfile(cand):
                return cand
    return None


def is_capcut_running() -> bool:
    if os.name != "nt":
        return False
    try:
        res = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq CapCut.exe", "/NH"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
        )
        return "CapCut.exe" in (res.stdout or "")
    except Exception:
        return False


def detect_capcut_environment(custom_root: Optional[str] = None) -> Dict[str, Any]:
    cfg = load_capcut_config()
    draft_root = (custom_root or cfg.get("draft_root") or get_default_capcut_draft_root()).strip()
    root_exists = os.path.isdir(draft_root)
    root_meta_path = os.path.join(draft_root, "root_meta_info.json")
    has_root_meta = os.path.isfile(root_meta_path)
    draft_dirs: List[str] = []
    compatible_json = False

    if root_exists:
        for name in os.listdir(draft_root):
            dp = os.path.join(draft_root, name)
            if os.path.isdir(dp):
                draft_dirs.append(name)
                dc = os.path.join(dp, "draft_content.json")
                if not compatible_json and os.path.isfile(dc):
                    try:
                        with open(dc, "rb") as fb:
                            head = fb.read(32).lstrip()
                        if head.startswith(b"{"):
                            compatible_json = True
                    except Exception:
                        pass

    return {
        "draft_root": draft_root,
        "root_exists": root_exists,
        "has_root_meta": has_root_meta,
        "draft_count": len(draft_dirs),
        "compatible_json": compatible_json or (root_exists and len(draft_dirs) == 0),
        "capcut_exe": find_capcut_exe(),
        "capcut_running": is_capcut_running(),
    }


# ---------------------------------------------------------------------------
# CapCut Draft Text Style Template Scanner & Cloner (Read-Only on Existing Drafts)
# ---------------------------------------------------------------------------

def _parse_font_name_from_content(content_str: str) -> str:
    try:
        obj = json.loads(content_str)
        styles = obj.get("styles") or []
        if styles:
            fpath = ((styles[0].get("font") or {}).get("path") or "").strip()
            if fpath:
                return os.path.splitext(os.path.basename(fpath))[0]
    except Exception:
        pass
    return "Default CapCut"


def list_capcut_style_templates(draft_root: str, limit: int = 35) -> List[Dict[str, str]]:
    """Return local drafts that contain a readable text subtitle style for optional cloning."""
    if not draft_root or not os.path.isdir(draft_root):
        return []
    candidates: List[Tuple[float, str, str]] = []
    for name in os.listdir(draft_root):
        dp = os.path.join(draft_root, name)
        dc = os.path.join(dp, "draft_content.json")
        if not (os.path.isdir(dp) and os.path.isfile(dc)):
            continue
        try:
            candidates.append((os.path.getmtime(dc), name, dc))
        except Exception:
            pass
    candidates.sort(key=lambda x: x[0], reverse=True)

    templates: List[Dict[str, str]] = []
    for _, name, dc in candidates[:80]:
        try:
            with open(dc, "r", encoding="utf-8") as f:
                data = json.load(f)
            texts = (data.get("materials") or {}).get("texts") or []
            for tx in texts:
                cstr = tx.get("content") or ""
                if cstr.startswith("{") and "styles" in cstr:
                    cobj = json.loads(cstr)
                    txt_sample = re.sub(r"\s+", " ", (cobj.get("text") or "")).strip()[:40]
                    font_lbl = _parse_font_name_from_content(cstr)
                    templates.append({
                        "draft_name": name,
                        "label": f"{name} · {font_lbl}" + (f' ("{txt_sample}")' if txt_sample else ""),
                    })
                    break
        except Exception:
            continue
        if len(templates) >= limit:
            break
    return templates


def extract_text_style_template(draft_root: str, draft_name: str) -> Optional[Dict[str, Any]]:
    """Read a valid text material and segment placement from an existing user CapCut draft."""
    if not draft_root or not draft_name:
        return None
    dc = os.path.join(draft_root, draft_name, "draft_content.json")
    if not os.path.isfile(dc):
        return None
    try:
        with open(dc, "r", encoding="utf-8") as f:
            data = json.load(f)
        texts = (data.get("materials") or {}).get("texts") or []
        chosen_mat = None
        for tx in texts:
            cstr = tx.get("content") or ""
            if cstr.startswith("{") and "styles" in cstr:
                chosen_mat = copy.deepcopy(tx)
                break
        if not chosen_mat:
            return None

        seg_clip = None
        mat_id = chosen_mat.get("id")
        for tr in data.get("tracks", []):
            if tr.get("type") == "text":
                for seg in tr.get("segments", []):
                    if seg.get("material_id") == mat_id and seg.get("clip"):
                        seg_clip = copy.deepcopy(seg["clip"])
                        break
                if seg_clip is None and tr.get("segments") and tr["segments"][0].get("clip"):
                    seg_clip = copy.deepcopy(tr["segments"][0]["clip"])
                if seg_clip is not None:
                    break
        return {"material": chosen_mat, "seg_clip": seg_clip}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 5-Mode Ken Burns Keyframe Engine (Scale + Position + Rotation)
# ---------------------------------------------------------------------------

def _make_kf_track(prop_type: str, points: List[Tuple[int, float]]) -> Dict[str, Any]:
    return {
        "id": _uid(),
        "material_id": "",
        "property_type": prop_type,
        "keyframe_list": [
            {
                "id": _uid(),
                "curveType": "Line",
                "time_offset": int(t_us),
                "left_control": {"x": 0.0, "y": 0.0},
                "right_control": {"x": 0.0, "y": 0.0},
                "values": [float(val)],
                "string_value": "",
                "graphID": "",
            }
            for t_us, val in points
        ],
    }


def _compute_cover_base_scale(img_w: int, img_h: int, canvas_w: int, canvas_h: int) -> float:
    """Guarantee image fills canvas completely without any black letterbox/pillarbox gap."""
    if img_w <= 0 or img_h <= 0 or canvas_w <= 0 or canvas_h <= 0:
        return 1.0
    img_ar = img_w / img_h
    can_ar = canvas_w / canvas_h
    if abs(img_ar - can_ar) < 0.015:
        return 1.0
    return max(img_ar / can_ar, can_ar / img_ar)


def _select_kb_pattern(
    mode_key: str,
    clip_idx: int,
    clip_text: str,
    prev_pattern: Optional[str],
) -> str:
    txt = (clip_text or "").lower()

    if mode_key == "adaptive":
        if any(k in txt for k in ("serang", "perang", "tembak", "ledak", "mati", "tewas", "jebak", "hancur", "darah", "meriam", "musuh", "krisis")):
            pool = ["dramatic_push_in", "diag_tl_br_in", "push_in_tilt_pos"]
        elif any(k in txt for k in ("lembah", "peta", "wilayah", "gunung", "sungai", "laut", "kota", "desa", "hutan", "barisan", "ribu", "pasukan", "seluruh")):
            pool = ["pull_out", "pan_left", "pan_right", "diag_bl_tr_out"]
        else:
            pool = ["slow_push_in", "slow_pull_out", "pan_right", "pan_left", "tilt_up"]
    elif mode_key == "cinematic":
        pool = ["slow_push_in", "pan_right", "slow_pull_out", "pan_left", "diag_tl_br_in", "tilt_up", "diag_bl_tr_out"]
    elif mode_key == "dramatic":
        pool = ["dramatic_push_in", "push_in_tilt_pos", "dramatic_pull_out", "push_in_tilt_neg", "fast_pan_right", "fast_pan_left"]
    elif mode_key == "handheld":
        pool = ["handheld_drift_a", "handheld_drift_b", "handheld_breathe_in", "handheld_breathe_out"]
    else:  # classic
        pool = ["subtle_in", "subtle_out", "subtle_pan_r", "subtle_pan_l"]

    chosen = pool[clip_idx % len(pool)]
    if chosen == prev_pattern and len(pool) > 1:
        chosen = pool[(clip_idx + 1) % len(pool)]
    return chosen


def build_ken_burns_keyframes(
    clip_idx: int,
    duration_us: int,
    clip_text: str,
    img_w: int,
    img_h: int,
    canvas_w: int,
    canvas_h: int,
    mode_key: str,
    prev_pattern: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], str]:
    """
    Build CapCut-native common_keyframes + base clip dict for 1 photo segment.
    Returns (initial_clip_dict, common_keyframes_list, chosen_pattern).
    """
    base_scale = _compute_cover_base_scale(img_w, img_h, canvas_w, canvas_h)
    dur_sec = max(0.4, duration_us / 1_000_000.0)
    end_t = max(200_000, duration_us)
    # Damp amplitude smoothly for short cuts (< 3.5s) and open up gently on longer cuts
    dur_factor = max(0.45, min(1.20, dur_sec / 5.5))
    ar = max(canvas_w / max(1, canvas_h), canvas_h / max(1, canvas_w))

    pattern = _select_kb_pattern(mode_key, clip_idx, clip_text, prev_pattern)

    # Waypoints: list of (time_us, rel_scale, pos_x, pos_y, rot_deg)
    waypoints: List[Tuple[int, float, float, float, float]] = []

    if pattern == "slow_push_in":
        s_end = 1.0 + 0.12 * dur_factor
        waypoints = [(0, 1.02, 0.0, 0.0, 0.0), (end_t, s_end, 0.0, 0.0, 0.0)]
    elif pattern == "slow_pull_out":
        s_start = 1.0 + 0.13 * dur_factor
        waypoints = [(0, s_start, 0.0, 0.0, 0.0), (end_t, 1.02, 0.0, 0.0, 0.0)]
    elif pattern in ("pull_out", "dramatic_pull_out"):
        s_start = 1.0 + (0.18 if "dramatic" in pattern else 0.14) * dur_factor
        waypoints = [(0, s_start, 0.0, 0.0, 0.0), (end_t, 1.02, 0.0, 0.0, 0.0)]
    elif pattern == "dramatic_push_in":
        # 3-point ease-out feel: strong initial push, gentle settle to end
        s_mid = 1.0 + 0.12 * dur_factor
        s_end = 1.0 + 0.18 * dur_factor
        waypoints = [
            (0, 1.02, 0.0, 0.0, 0.0),
            (int(end_t * 0.40), s_mid, 0.0, 0.01, 0.0),
            (end_t, s_end, 0.0, 0.0, 0.0),
        ]
    elif pattern == "push_in_tilt_pos":
        s_end = 1.0 + 0.17 * dur_factor
        waypoints = [(0, 1.04, -0.02, 0.0, -0.5), (end_t, s_end, 0.02, -0.01, 0.9)]
    elif pattern == "push_in_tilt_neg":
        s_end = 1.0 + 0.17 * dur_factor
        waypoints = [(0, 1.04, 0.02, 0.0, 0.5), (end_t, s_end, -0.02, -0.01, -0.9)]
    elif pattern in ("pan_right", "fast_pan_right"):
        dx = (0.075 if "fast" in pattern else 0.055) * dur_factor
        waypoints = [(0, 1.12, -dx, 0.0, 0.0), (end_t, 1.14, dx, 0.0, 0.0)]
    elif pattern in ("pan_left", "fast_pan_left"):
        dx = (0.075 if "fast" in pattern else 0.055) * dur_factor
        waypoints = [(0, 1.12, dx, 0.0, 0.0), (end_t, 1.14, -dx, 0.0, 0.0)]
    elif pattern == "tilt_up":
        dy = 0.055 * dur_factor
        waypoints = [(0, 1.11, 0.0, -dy, 0.0), (end_t, 1.13, 0.0, dy, 0.0)]
    elif pattern == "diag_tl_br_in":
        d = 0.045 * dur_factor
        waypoints = [(0, 1.09, -d, d, 0.0), (end_t, 1.09 + 0.09 * dur_factor, d, -d, 0.0)]
    elif pattern == "diag_bl_tr_out":
        d = 0.045 * dur_factor
        waypoints = [(0, 1.10 + 0.08 * dur_factor, -d, -d, 0.0), (end_t, 1.09, d, d, 0.0)]
    elif pattern.startswith("handheld_"):
        sign = 1.0 if pattern.endswith(("a", "in")) else -1.0
        t1, t2 = int(end_t * 0.33), int(end_t * 0.67)
        if "out" in pattern:
            s0, s1, s2, s3 = 1.14, 1.11, 1.08, 1.05
        else:
            s0, s1, s2, s3 = 1.05, 1.08, 1.11, 1.14
        waypoints = [
            (0, s0, -0.025 * sign, -0.012 * sign, -0.25 * sign),
            (t1, s1, 0.015 * sign, 0.018 * sign, 0.35 * sign),
            (t2, s2, -0.012 * sign, 0.022 * sign, -0.20 * sign),
            (end_t, s3, 0.025 * sign, -0.010 * sign, 0.30 * sign),
        ]
    elif pattern == "subtle_out":
        waypoints = [(0, 1.06, 0.0, 0.0, 0.0), (end_t, 1.01, 0.0, 0.0, 0.0)]
    elif pattern == "subtle_pan_r":
        waypoints = [(0, 1.06, -0.025, 0.0, 0.0), (end_t, 1.07, 0.025, 0.0, 0.0)]
    elif pattern == "subtle_pan_l":
        waypoints = [(0, 1.06, 0.025, 0.0, 0.0), (end_t, 1.07, -0.025, 0.0, 0.0)]
    else:  # subtle_in
        waypoints = [(0, 1.01, 0.0, 0.0, 0.0), (end_t, 1.06, 0.0, 0.0, 0.0)]

    # Mathematical Zero-Black-Edge Safety Clamping across all waypoints
    sx_pts: List[Tuple[int, float]] = []
    sy_pts: List[Tuple[int, float]] = []
    px_pts: List[Tuple[int, float]] = []
    py_pts: List[Tuple[int, float]] = []
    rot_pts: List[Tuple[int, float]] = []

    has_pan_x = any(abs(p[2]) > 1e-5 for p in waypoints)
    has_pan_y = any(abs(p[3]) > 1e-5 for p in waypoints)
    has_rot = any(abs(p[4]) > 1e-5 for p in waypoints)

    for t_us, rel_s, px, py, rot_d in waypoints:
        rot_rad = math.radians(abs(rot_d))
        rot_safe = math.cos(rot_rad) + ar * math.sin(rot_rad) if abs(rot_d) > 1e-4 else 1.0
        pan_safe = 1.0 + max(abs(px), abs(py)) * 1.15
        min_safe_scale = base_scale * max(rot_safe, pan_safe) + 0.012
        final_s = max(base_scale * rel_s, min_safe_scale)

        sx_pts.append((t_us, final_s))
        sy_pts.append((t_us, final_s))
        px_pts.append((t_us, px))
        py_pts.append((t_us, py))
        rot_pts.append((t_us, rot_d))

    common_kfs: List[Dict[str, Any]] = [
        _make_kf_track("KFTypeScaleX", sx_pts),
        _make_kf_track("KFTypeScaleY", sy_pts),
    ]
    if has_pan_x:
        common_kfs.append(_make_kf_track("KFTypePositionX", px_pts))
    if has_pan_y:
        common_kfs.append(_make_kf_track("KFTypePositionY", py_pts))
    if has_rot:
        common_kfs.append(_make_kf_track("KFTypeRotation", rot_pts))

    init_clip = {
        "scale": {"x": sx_pts[0][1], "y": sy_pts[0][1]},
        "rotation": rot_pts[0][1],
        "transform": {"x": px_pts[0][1], "y": py_pts[0][1]},
        "flip": {"vertical": False, "horizontal": False},
        "alpha": 1.0,
    }
    return init_clip, common_kfs, pattern


# ---------------------------------------------------------------------------
# Subtitle Track Builder (Strict 1-Line CapCut Subtitles + Style Cloning)
# ---------------------------------------------------------------------------

def _srt_ts_to_us(ts_str: str) -> int:
    m = re.match(r"^\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*$", ts_str)
    if not m:
        return 0
    hh, mm, ss, ms = map(int, m.groups())
    return ((hh * 3600 + mm * 60 + ss) * 1000 + ms) * 1000


def parse_srt_entries(srt_content: str) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if not srt_content or not srt_content.strip():
        return entries
    blocks = re.split(r"\n\s*\n+", srt_content.lstrip("\ufeff").strip())
    for b in blocks:
        lines = [ln.strip() for ln in b.splitlines() if ln.strip()]
        ts_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), -1)
        if ts_idx < 0 or ts_idx + 1 >= len(lines):
            continue
        parts = lines[ts_idx].split("-->")
        if len(parts) != 2:
            continue
        start_us = _srt_ts_to_us(parts[0])
        end_us = _srt_ts_to_us(parts[1])
        txt = re.sub(r"\s+", " ", " ".join(lines[ts_idx + 1:])).strip()
        if not txt or end_us <= start_us:
            continue
        entries.append({
            "start_us": start_us,
            "duration_us": max(200_000, end_us - start_us),
            "text": txt,
        })
    # Ensure non-overlapping chronological order
    entries.sort(key=lambda e: e["start_us"])
    for i in range(len(entries) - 1):
        cur_end = entries[i]["start_us"] + entries[i]["duration_us"]
        nxt_start = entries[i + 1]["start_us"]
        if cur_end > nxt_start:
            entries[i]["duration_us"] = max(150_000, nxt_start - entries[i]["start_us"])
    return entries


def build_subtitle_entries_for_capcut(
    subtitle_mode: str,
    transcript_data: Optional[Dict[str, Any]] = None,
    srt_capcut_path: Optional[str] = None,
    srt_adaptive_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    mode = (subtitle_mode or "none").lower().strip()
    if mode == "none" or "tanpa" in mode:
        return []

    if ("adaptif" in mode or "kinetic" in mode or "1–2" in mode or "1-2" in mode) and srt_adaptive_path and os.path.isfile(srt_adaptive_path):
        with open(srt_adaptive_path, "r", encoding="utf-8-sig") as f:
            entries = parse_srt_entries(f.read())
        if entries:
            return entries

    # Primary: strict 1-line CapCut subtitles from words or cached file
    words = (transcript_data or {}).get("words") or []
    if words:
        srt_txt = build_capcut_srt_from_words(words)
        entries = parse_srt_entries(srt_txt)
        if entries:
            return entries

    if srt_capcut_path and os.path.isfile(srt_capcut_path):
        with open(srt_capcut_path, "r", encoding="utf-8-sig") as f:
            return parse_srt_entries(f.read())
    return []


def _make_text_material_from_template(
    mat_id: str,
    text: str,
    template_mat: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    clean_txt = re.sub(r"\s+", " ", text).strip()
    if template_mat:
        mat = copy.deepcopy(template_mat)
        mat["id"] = mat_id
        mat["name"] = _uid()
        mat["recognize_text"] = clean_txt
        mat["recognize_task_id"] = ""
        mat["words"] = {"end_time": [], "start_time": [], "text": []}
        try:
            cobj = json.loads(mat.get("content", "{}"))
            cobj["text"] = clean_txt
            styles = cobj.get("styles") or []
            if styles:
                base_style = copy.deepcopy(styles[0])
                base_style["range"] = [0, len(clean_txt)]
                cobj["styles"] = [base_style]
            mat["content"] = json.dumps(cobj, ensure_ascii=False, separators=(",", ":"))
            return mat
        except Exception:
            pass

    content_obj = {
        "text": clean_txt,
        "styles": [
            {
                "fill": {
                    "alpha": 1.0,
                    "content": {
                        "render_type": "solid",
                        "solid": {"alpha": 1.0, "color": DEFAULT_TEXT_STYLE_SPEC["color"]},
                    },
                },
                "strokes": [
                    {
                        "content": {
                            "render_type": "solid",
                            "solid": {"alpha": 1.0, "color": DEFAULT_TEXT_STYLE_SPEC["stroke_color"]},
                        },
                        "width": DEFAULT_TEXT_STYLE_SPEC["stroke_width"],
                    }
                ],
                "shadows": [
                    {
                        "alpha": DEFAULT_TEXT_STYLE_SPEC["shadow_alpha"],
                        "angle": -45.0,
                        "content": {
                            "render_type": "solid",
                            "solid": {"alpha": 1.0, "color": [0.0, 0.0, 0.0]},
                        },
                        "diffuse": 0.12,
                        "distance": 4.0,
                        "enable": True,
                    }
                ],
                "size": DEFAULT_TEXT_STYLE_SPEC["size"],
                "bold": True,
                "useLetterColor": True,
                "range": [0, len(clean_txt)],
            }
        ],
    }
    return {
        "add_type": 2,
        "alignment": 1,
        "autoAdaptCanvasEnabled": True,
        "background_alpha": 1.0,
        "background_color": "",
        "background_fill": "",
        "background_height": 0.14,
        "background_horizontal_offset": 0.0,
        "background_round_radius": 0.0,
        "background_style": 0,
        "background_vertical_offset": 0.0,
        "background_width": 0.14,
        "base_content": "",
        "bold_width": 0.0,
        "border_alpha": 1.0,
        "border_color": "#000000",
        "border_mode": 0,
        "border_width": 0.08,
        "caption_template_info": {"category_id": "", "category_name": "", "effect_id": "", "is_new": False, "path": "", "request_id": "", "resource_id": "", "resource_name": "", "source_platform": 0},
        "check_flag": 7,
        "combo_info": {"text_templates": []},
        "content": json.dumps(content_obj, ensure_ascii=False, separators=(",", ":")),
        "fixed_height": -1.0,
        "fixed_width": -1.0,
        "force_apply_line_max_width": False,
        "global_alpha": 1.0,
        "group_id": "",
        "has_shadow": True,
        "id": mat_id,
        "initial_scale": 1.0,
        "is_rich_text": False,
        "italic_degree": 0,
        "ktv_color": "",
        "language": "",
        "layer_weight": 1,
        "letter_spacing": 0.0,
        "line_feed": 1,
        "line_max_width": 0.88,
        "line_spacing": 0.02,
        "multi_language_current": "none",
        "name": _uid(),
        "original_size": [],
        "preset_category": "",
        "preset_category_id": "",
        "preset_has_set_alignment": False,
        "preset_id": "",
        "preset_index": 0,
        "preset_name": "",
        "recognize_model": "",
        "recognize_task_id": "",
        "recognize_text": clean_txt,
        "relevance_segment": [],
        "shadow_alpha": 0.72,
        "shadow_angle": -45.0,
        "shadow_color": "#000000",
        "shadow_distance": 4.0,
        "shadow_point": {"x": 0.63, "y": -0.63},
        "shape_clip_x": False,
        "shape_clip_y": False,
        "source_from": "",
        "style_name": "",
        "sub_type": 0,
        "subtitle_keywords": None,
        "subtitle_template_original_fontsize": 0.0,
        "text_alpha": 1.0,
        "text_color": "#FFFFFF",
        "text_curve": None,
        "text_exceeds_path_process_type": 0,
        "text_loop_path": False,
        "text_preset_resource_id": "",
        "text_size": 30,
        "text_to_audio_ids": [],
        "type": "text",
        "typesetting": 0,
        "underline": False,
        "underline_offset": 0.22,
        "underline_width": 0.05,
        "use_effect_default_color": False,
        "words": {"end_time": [], "start_time": [], "text": []},
    }


# ---------------------------------------------------------------------------
# CapCut Draft Schema Skeletons & Safe Registration
# ---------------------------------------------------------------------------

def _empty_materials() -> Dict[str, List[Any]]:
    keys = [
        "flowers", "videos", "tail_leaders", "audios", "images", "texts", "effects", "stickers",
        "canvases", "transitions", "audio_effects", "audio_fades", "beats", "material_animations",
        "placeholders", "placeholder_infos", "speeds", "common_mask", "chromas", "text_templates",
        "realtime_denoises", "audio_pannings", "audio_pitch_shifts", "video_trackings", "hsl",
        "drafts", "color_curves", "hsl_curves", "primary_color_wheels", "log_color_wheels",
        "video_effects", "ai_text_effects", "audio_balances", "handwrites", "manual_deformations",
        "manual_beautys", "plugin_effects", "sound_channel_mappings", "green_screens", "shapes",
        "material_colors", "digital_humans", "digital_human_model_dressing", "smart_crops",
        "ai_translates", "audio_track_indexes", "loudnesses", "vocal_beautifys",
        "vocal_separations", "smart_relights", "time_marks", "multi_language_refs",
        "video_shadows", "video_strokes", "video_radius",
    ]
    return {k: [] for k in keys}


def _make_photo_material(mat_id: str, abs_img_path: str, w: int, h: int) -> Dict[str, Any]:
    return {
        "id": mat_id,
        "unique_id": "",
        "type": "photo",
        "duration": 10_800_000_000,
        "path": _capcut_path(abs_img_path),
        "media_path": "",
        "local_id": "",
        "has_audio": False,
        "reverse_path": "",
        "intensifies_path": "",
        "reverse_intensifies_path": "",
        "intensifies_audio_path": "",
        "cartoon_path": "",
        "width": int(w),
        "height": int(h),
        "category_id": "",
        "category_name": "local",
        "material_id": "",
        "material_name": os.path.basename(abs_img_path),
        "material_url": "",
        "crop": {
            "upper_left_x": 0.0, "upper_left_y": 0.0,
            "upper_right_x": 1.0, "upper_right_y": 0.0,
            "lower_left_x": 0.0, "lower_left_y": 1.0,
            "lower_right_x": 1.0, "lower_right_y": 1.0,
        },
        "crop_ratio": "free",
        "audio_fade": None,
        "crop_scale": 1.0,
        "extra_type_option": 0,
        "stable": {"stable_level": 0, "matrix_path": "", "time_range": {"start": 0, "duration": 0}},
        "matting": {"flag": 0, "path": "", "custom_matting_id": "", "expansion": 0, "feather": 0, "has_use_quick_brush": False, "has_use_quick_eraser": False, "interactiveTime": [], "reverse": False, "strokes": []},
        "check_flag": 62978047,
        "formula_id": "",
        "source_platform": 0,
        "aigc_type": "none",
    }


def _make_audio_material(mat_id: str, abs_audio_path: str, duration_us: int) -> Dict[str, Any]:
    return {
        "id": mat_id,
        "unique_id": "",
        "type": "extract_music",
        "name": os.path.basename(abs_audio_path),
        "duration": int(duration_us),
        "path": _capcut_path(abs_audio_path),
        "category_name": "local",
        "wave_points": [],
        "music_id": "",
        "app_id": 0,
        "text_id": "",
        "tone_type": "",
        "source_platform": 0,
        "video_id": "",
        "effect_id": "",
        "resource_id": "",
        "third_resource_id": "",
        "category_id": "",
        "intensifies_path": "",
        "formula_id": "",
        "check_flag": 1,
        "team_id": "",
        "local_material_id": "",
        "tone_speaker": "",
        "mock_tone_speaker": "",
        "tone_effect_id": "",
        "tone_effect_name": "",
        "tone_platform": "",
        "cloned_model_type": "",
        "tone_category_id": "",
        "tone_category_name": "",
        "tone_second_category_id": "",
        "tone_second_category_name": "",
        "tone_emotion_name_key": "",
        "tone_emotion_style": "",
        "tone_emotion_role": "",
        "tone_emotion_selection": "",
        "tone_emotion_scale": 0.0,
    }


def _get_image_size(path: str, fallback_w: int, fallback_h: int) -> Tuple[int, int]:
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return fallback_w, fallback_h


def _safe_folder_name(draft_root: str, desired_name: str) -> str:
    clean = re.sub(r'[\\/:*?"<>|]+', "_", (desired_name or "NarraCut_Draft").strip()).strip(" .")
    if not clean:
        clean = "NarraCut_Draft"
    cand = clean
    idx = 2
    while os.path.exists(os.path.join(draft_root, cand)):
        cand = f"{clean}_{idx:02d}"
        idx += 1
    return cand


def _atomic_json_dump(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_p = f"{path}.narracut_tmp"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp_p, path)


def _register_in_root_meta(draft_root: str, entry: Dict[str, Any]) -> None:
    rm_path = os.path.join(draft_root, "root_meta_info.json")
    now_us = int(time.time() * 1_000_000)
    if os.path.isfile(rm_path):
        bak_path = os.path.join(draft_root, "root_meta_info.json.narracut.bak")
        shutil.copy2(rm_path, bak_path)
        with open(rm_path, "r", encoding="utf-8") as f:
            rm_data = json.load(f)
    else:
        rm_data = {
            "all_draft_store": [],
            "draft_ids": 1,
            "root_path": _capcut_path(draft_root),
        }

    stores = [s for s in rm_data.get("all_draft_store", []) if s.get("draft_fold_path") != entry["draft_fold_path"]]
    stores.insert(0, entry)
    rm_data["all_draft_store"] = stores
    rm_data["draft_ids"] = int(rm_data.get("draft_ids", 0)) + 1
    rm_data["root_path"] = _capcut_path(draft_root)
    entry["tm_draft_modified"] = now_us
    _atomic_json_dump(rm_path, rm_data)


# ---------------------------------------------------------------------------
# Main Mode-1 Exporter Entrypoint
# ---------------------------------------------------------------------------

def export_timeline_to_capcut(
    project_name: str,
    clips: List[Dict[str, Any]],
    image_dir: str,
    vo_audio_path: str,
    vo_duration_sec: float,
    draft_root: Optional[str] = None,
    capcut_project_name: Optional[str] = None,
    canvas_width: int = 1920,
    canvas_height: int = 1080,
    enable_ken_burns: bool = True,
    ken_burns_mode: str = "Adaptif Narasi (Rekomendasi)",
    subtitle_mode: str = "capcut_1line",
    style_template_draft: Optional[str] = None,
    transcript_data: Optional[Dict[str, Any]] = None,
    srt_capcut_path: Optional[str] = None,
    srt_adaptive_path: Optional[str] = None,
    fps: int = 30,
) -> Dict[str, Any]:
    """
    Create a genuine CapCut Desktop v9.x local draft from NarraCut timeline & audio.
    Never modifies or deletes existing user drafts.
    """
    if not clips:
        raise ValueError("Timeline klip kosong.")
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Folder gambar tidak ditemukan: {image_dir}")
    if not vo_audio_path or not os.path.isfile(vo_audio_path):
        raise FileNotFoundError(f"File audio VO tidak ditemukan: {vo_audio_path}")

    resolved_root = (draft_root or load_capcut_config().get("draft_root") or get_default_capcut_draft_root()).strip()
    os.makedirs(resolved_root, exist_ok=True)

    desired_name = (capcut_project_name or f"NarraCut_{project_name}").strip()
    folder_name = _safe_folder_name(resolved_root, desired_name)
    draft_dir = os.path.join(resolved_root, folder_name)
    timeline_id = _uid()
    draft_id = _uid()
    project_uuid = _uid()
    timeline_sub_dir = os.path.join(draft_dir, "Timelines", timeline_id)

    for sub in ("Resources", "common_attachment", "adjust_mask", "matting", "smart_crop", "subdraft", "qr_upload"):
        os.makedirs(os.path.join(draft_dir, sub), exist_ok=True)
    for sub in ("attachment", "common_attachment"):
        os.makedirs(os.path.join(timeline_sub_dir, sub), exist_ok=True)

    mode_key = KEN_BURNS_MODES.get(ken_burns_mode, {}).get("key", "adaptive")
    now_us = int(time.time() * 1_000_000)
    now_sec = int(time.time())

    # Exact total timeline duration in microseconds
    clip_end_sec = max(float(c.get("end", 0.0)) for c in clips)
    total_sec = max(float(vo_duration_sec or 0.0), clip_end_sec)
    total_us = max(1_000_000, int(round(total_sec * 1_000_000)))
    audio_us = max(1_000_000, int(round((float(vo_duration_sec or 0.0) or total_sec) * 1_000_000)))

    materials = _empty_materials()
    video_segments: List[Dict[str, Any]] = []
    audio_segments: List[Dict[str, Any]] = []
    text_segments: List[Dict[str, Any]] = []

    # ── TRACK 0: PHOTO / VIDEO TIMELINE (Contiguous + Ken Burns Keyframes) ──
    cursor_us = 0
    prev_pattern: Optional[str] = None
    first_img_abs: Optional[str] = None
    draft_mat_photos: List[Dict[str, Any]] = []

    n_clips = len(clips)
    for idx, clip in enumerate(clips):
        fname = clip.get("filename", "")
        img_abs = os.path.abspath(os.path.join(image_dir, fname))
        if not os.path.isfile(img_abs):
            raise FileNotFoundError(f"Gambar klip tidak ditemukan: {img_abs}")
        if first_img_abs is None:
            first_img_abs = img_abs

        if idx == n_clips - 1:
            seg_dur_us = max(100_000, total_us - cursor_us)
        else:
            raw_end_us = int(round(float(clip.get("end", 0.0)) * 1_000_000))
            seg_dur_us = max(100_000, raw_end_us - cursor_us)

        iw, ih = _get_image_size(img_abs, canvas_width, canvas_height)
        mat_id = _uid()
        materials["videos"].append(_make_photo_material(mat_id, img_abs, iw, ih))

        draft_mat_photos.append({
            "create_time": now_sec,
            "duration": 5_000_000,
            "extra_info": fname,
            "file_Path": _capcut_path(img_abs),
            "height": ih,
            "id": _uid(),
            "import_time": now_sec,
            "import_time_ms": now_sec * 1000,
            "md5": "",
            "metetype": "photo",
            "roughcut_time_range": {"duration": -1, "start": -1},
            "sub_time_range": {"duration": -1, "start": -1},
            "type": 0,
            "width": iw,
        })

        spd_id, cvs_id, scm_id, voc_id, anim_id = _uid(), _uid(), _uid(), _uid(), _uid()
        materials["speeds"].append({"id": spd_id, "type": "speed", "mode": 0, "speed": 1.0, "curve_speed": None})
        materials["canvases"].append({"id": cvs_id, "type": "canvas_color", "color": "", "blur": 0.0, "image": "", "album_image": "", "image_id": "", "image_name": "", "source_platform": 0, "team_id": ""})
        materials["sound_channel_mappings"].append({"id": scm_id, "type": "", "audio_channel_mapping": 0, "is_config_open": False})
        materials["vocal_separations"].append({"id": voc_id, "type": "vocal_separation", "choice": 0, "removed_sounds": [], "time_range": None, "production_path": "", "final_algorithm": "", "enter_from": ""})
        materials["material_animations"].append({"id": anim_id, "type": "sticker_animation", "animations": [], "multi_language_current": "none"})

        if enable_ken_burns:
            init_clip, common_kfs, prev_pattern = build_ken_burns_keyframes(
                clip_idx=idx,
                duration_us=seg_dur_us,
                clip_text=clip.get("text", ""),
                img_w=iw,
                img_h=ih,
                canvas_w=canvas_width,
                canvas_h=canvas_height,
                mode_key=mode_key,
                prev_pattern=prev_pattern,
            )
        else:
            bs = _compute_cover_base_scale(iw, ih, canvas_width, canvas_height)
            init_clip = {
                "scale": {"x": bs, "y": bs},
                "rotation": 0.0,
                "transform": {"x": 0.0, "y": 0.0},
                "flip": {"vertical": False, "horizontal": False},
                "alpha": 1.0,
            }
            common_kfs = []

        video_segments.append({
            "id": _uid(),
            "source_timerange": {"start": 0, "duration": seg_dur_us},
            "target_timerange": {"start": cursor_us, "duration": seg_dur_us},
            "render_timerange": {"start": 0, "duration": 0},
            "desc": "",
            "state": 0,
            "speed": 1.0,
            "is_loop": False,
            "is_tone_modify": False,
            "reverse": False,
            "intensifies_audio": False,
            "cartoon": False,
            "volume": 1.0,
            "last_nonzero_volume": 1.0,
            "clip": init_clip,
            "uniform_scale": {"on": True, "value": 1.0},
            "material_id": mat_id,
            "extra_material_refs": [spd_id, cvs_id, scm_id, voc_id, anim_id],
            "render_index": 0,
            "keyframe_refs": [],
            "common_keyframes": common_kfs,
            "enable_lut": False,
            "enable_adjust": False,
            "enable_hsl": False,
            "visible": True,
            "group_id": "",
            "enable_color_curves": True,
            "enable_hsl_curves": True,
            "track_render_index": 0,
            "hdr_settings": {"intensity": 1.0, "mode": 1, "nits": 1000},
            "enable_color_wheels": True,
            "track_attribute": 0,
            "is_placeholder": False,
            "template_id": "",
            "template_scene": "default",
            "responsive_layout": {"enable": False, "horizontal_pos_layout": 0, "size_layout": 0, "target_follow": "", "vertical_pos_layout": 0},
            "caption_info": None,
            "color_correct_alg_result": "",
            "enable_color_match_adjust": False,
            "enable_video_mask": True,
            "intensifies_audio_path": "",
            "is_tone_modify": False,
            "lyric_index": -1,
            "raw_segment_id": "",
            "source": "segmentsourcenormal",
        })
        cursor_us += seg_dur_us

    # ── TRACK 1: VOICEOVER AUDIO ──
    vo_abs = os.path.abspath(vo_audio_path)
    au_mat_id = _uid()
    materials["audios"].append(_make_audio_material(au_mat_id, vo_abs, audio_us))
    a_spd, a_scm, a_voc = _uid(), _uid(), _uid()
    materials["speeds"].append({"id": a_spd, "type": "speed", "mode": 0, "speed": 1.0, "curve_speed": None})
    materials["sound_channel_mappings"].append({"id": a_scm, "type": "", "audio_channel_mapping": 0, "is_config_open": False})
    materials["vocal_separations"].append({"id": a_voc, "type": "vocal_separation", "choice": 0, "removed_sounds": [], "time_range": None, "production_path": "", "final_algorithm": "", "enter_from": ""})

    audio_segments.append({
        "id": _uid(),
        "source_timerange": {"start": 0, "duration": audio_us},
        "target_timerange": {"start": 0, "duration": audio_us},
        "render_timerange": {"start": 0, "duration": 0},
        "desc": "",
        "state": 0,
        "speed": 1.0,
        "is_loop": False,
        "is_tone_modify": False,
        "reverse": False,
        "intensifies_audio": False,
        "cartoon": False,
        "volume": 1.0,
        "last_nonzero_volume": 1.0,
        "clip": None,
        "uniform_scale": None,
        "material_id": au_mat_id,
        "extra_material_refs": [a_spd, a_scm, a_voc],
        "render_index": 0,
        "keyframe_refs": [],
        "common_keyframes": [],
        "enable_lut": False,
        "enable_adjust": False,
        "enable_hsl": False,
        "visible": True,
        "group_id": "",
        "enable_color_curves": True,
        "enable_hsl_curves": True,
        "track_render_index": 1,
        "hdr_settings": None,
        "enable_color_wheels": True,
        "track_attribute": 0,
        "is_placeholder": False,
        "template_id": "",
        "template_scene": "default",
    })

    # ── TRACK 2: NATIVE 1-LINE CAPCUT SUBTITLES (Optional + Style Cloned) ──
    sub_entries = build_subtitle_entries_for_capcut(
        subtitle_mode=subtitle_mode,
        transcript_data=transcript_data,
        srt_capcut_path=srt_capcut_path,
        srt_adaptive_path=srt_adaptive_path,
    )
    tpl_bundle = extract_text_style_template(resolved_root, style_template_draft) if style_template_draft else None
    tpl_mat = tpl_bundle.get("material") if tpl_bundle else None
    tpl_clip = tpl_bundle.get("seg_clip") if tpl_bundle else None

    for se in sub_entries:
        t_mat_id = _uid()
        t_anim_id = _uid()
        materials["texts"].append(_make_text_material_from_template(t_mat_id, se["text"], tpl_mat))
        materials["material_animations"].append({"id": t_anim_id, "type": "sticker_animation", "animations": [], "multi_language_current": "none"})

        seg_clip = copy.deepcopy(tpl_clip) if tpl_clip else {
            "scale": {"x": 1.0, "y": 1.0},
            "rotation": 0.0,
            "transform": {"x": 0.0, "y": -0.78 if canvas_height > canvas_width else -0.82},
            "flip": {"vertical": False, "horizontal": False},
            "alpha": 1.0,
        }
        text_segments.append({
            "id": _uid(),
            "source_timerange": None,
            "target_timerange": {"start": se["start_us"], "duration": se["duration_us"]},
            "render_timerange": {"start": 0, "duration": 0},
            "desc": "",
            "state": 0,
            "speed": 1.0,
            "is_loop": False,
            "is_tone_modify": False,
            "reverse": False,
            "intensifies_audio": False,
            "cartoon": False,
            "volume": 1.0,
            "last_nonzero_volume": 1.0,
            "clip": seg_clip,
            "uniform_scale": {"on": True, "value": 1.0},
            "material_id": t_mat_id,
            "extra_material_refs": [t_anim_id],
            "render_index": 14000,
            "keyframe_refs": [],
            "common_keyframes": [],
            "enable_lut": False,
            "enable_adjust": False,
            "enable_hsl": False,
            "visible": True,
            "group_id": "",
            "enable_color_curves": True,
            "enable_hsl_curves": True,
            "track_render_index": 2,
            "hdr_settings": None,
            "enable_color_wheels": True,
            "track_attribute": 0,
            "is_placeholder": False,
            "template_id": "",
            "template_scene": "default",
        })

    tracks: List[Dict[str, Any]] = [
        {
            "id": _uid(),
            "type": "video",
            "flag": 0,
            "attribute": 0,
            "name": "",
            "is_default_name": True,
            "segments": video_segments,
        },
        {
            "id": _uid(),
            "type": "audio",
            "flag": 0,
            "attribute": 0,
            "name": "",
            "is_default_name": True,
            "segments": audio_segments,
        },
    ]
    if text_segments:
        tracks.append({
            "id": _uid(),
            "type": "text",
            "flag": 1,
            "attribute": 0,
            "name": "",
            "is_default_name": True,
            "segments": text_segments,
        })

    ratio_str = f"{canvas_width}:{canvas_height}"
    if (canvas_width, canvas_height) == (1920, 1080):
        ratio_str = "16:9"
    elif (canvas_width, canvas_height) == (1080, 1920):
        ratio_str = "9:16"

    draft_content = {
        "id": timeline_id,
        "version": CAPCUT_SCHEMA_VERSION,
        "new_version": CAPCUT_NEW_VERSION,
        "name": "",
        "duration": max(total_us, cursor_us, audio_us),
        "create_time": now_sec,
        "update_time": now_sec,
        "fps": float(fps),
        "is_drop_frame_timecode": False,
        "color_space": 0,
        "config": {
            "video_mute": False,
            "record_audio_last_index": 1,
            "extract_audio_last_index": 1,
            "original_sound_last_index": 1,
            "subtitle_recognition_id": "",
            "subtitle_taskinfo": [],
            "lyrics_recognition_id": "",
            "lyrics_taskinfo": [],
            "subtitle_sync": True,
            "lyrics_sync": True,
            "voice_change_sync": False,
            "sticker_max_index": 1,
            "adjust_max_index": 1,
            "material_save_mode": 0,
            "export_range": None,
            "maintrack_adsorb": True,
            "combination_max_index": 1,
            "attachment_info": [],
            "zoom_info_params": None,
            "system_font_list": [],
            "multi_language_mode": "none",
            "multi_language_main": "none",
            "multi_language_current": "none",
            "multi_language_list": [],
            "use_float_render": False,
        },
        "canvas_config": {
            "ratio": ratio_str,
            "width": int(canvas_width),
            "height": int(canvas_height),
            "background": None,
        },
        "tracks": tracks,
        "group_container": None,
        "materials": materials,
        "keyframes": {k: [] for k in ("videos", "audios", "texts", "stickers", "filters", "adjusts", "handwrites", "effects")},
        "keyframe_graph_list": [],
        "platform": {
            "os": "windows",
            "os_version": "10.0",
            "app_id": 359289,
            "app_version": "9.7.1",
            "app_source": "cc",
            "device_id": "",
            "hard_disk_id": "",
            "mac_address": "",
        },
        "last_modified_platform": {
            "os": "windows",
            "os_version": "10.0",
            "app_id": 359289,
            "app_version": "9.7.1",
            "app_source": "cc",
            "device_id": "",
            "hard_disk_id": "",
            "mac_address": "",
        },
        "mutable_config": None,
        "cover": None,
        "retouch_cover": None,
        "extra_info": None,
        "relationships": [],
        "mixed_track_mode_on": False,
        "render_index_track_mode_on": False,
        "free_render_index_mode_on": False,
        "static_cover_image_path": "",
        "source": "default",
        "time_marks": None,
        "path": "",
        "lyrics_effects": [],
        "uneven_animation_template_info": {"composition": "", "content": "", "order": "", "sub_template_info_list": []},
        "draft_type": "video",
        "smart_ads_info": {"draft_url": "", "page_from": "", "routine": ""},
        "function_assistant_info": {"audio_noise_segid_list": [], "auto_adjust": False, "auto_adjust_segid_list": [], "auto_caption": False, "auto_caption_segid_list": [], "auto_caption_template_id": "", "color_correction": False, "color_correction_segid_list": [], "enhance_quality": False, "enhance_quality_segid_list": [], "enhance_voice_segid_list": [], "eye_correction": False, "eye_correction_segid_list": [], "normalize_loudness": False, "normalize_loudness_segid_list": [], "smooth_slow_motion": False, "smooth_slow_motion_segid_list": [], "video_noise_segid_list": []},
    }

    # Write draft_cover.jpg in both draft root and Timelines/<timeline_id>/
    cover_root = os.path.join(draft_dir, "draft_cover.jpg")
    cover_sub = os.path.join(timeline_sub_dir, "draft_cover.jpg")
    if first_img_abs and os.path.isfile(first_img_abs):
        try:
            with Image.open(first_img_abs) as im:
                im = im.convert("RGB")
                im.thumbnail((640, 640), Image.Resampling.LANCZOS)
                im.save(cover_root, format="JPEG", quality=85)
                im.save(cover_sub, format="JPEG", quality=85)
        except Exception:
            pass

    # Write identical draft_content.json & .bak in root AND Timelines/<timeline_id>/
    for target_dir in (draft_dir, timeline_sub_dir):
        _atomic_json_dump(os.path.join(target_dir, "draft_content.json"), draft_content)
        _atomic_json_dump(os.path.join(target_dir, "draft_content.json.bak"), draft_content)

    # Timelines/project.json & timeline_layout.json (CapCut 9.x requirement)
    tl_project = {
        "config": {"color_space": -1, "mixed_track_mode_on": False, "render_index_track_mode_on": False, "use_float_render": False},
        "create_time": now_us,
        "id": project_uuid,
        "main_timeline_id": timeline_id,
        "timelines": [
            {
                "create_time": now_us,
                "id": timeline_id,
                "is_marked_delete": False,
                "name": "Timeline 01",
                "update_time": now_us,
            }
        ],
    }
    _atomic_json_dump(os.path.join(draft_dir, "Timelines", "project.json"), tl_project)
    _atomic_json_dump(os.path.join(draft_dir, "Timelines", "project.json.bak"), tl_project)
    _atomic_json_dump(
        os.path.join(draft_dir, "timeline_layout.json"),
        {
            "dockItems": [{"dockIndex": 0, "ratio": 1, "timelineIds": [timeline_id], "timelineNames": ["Timeline 01"]}],
            "layoutOrientation": 1,
        },
    )

    # Draft auxiliary JSON files expected by CapCut PC
    draft_fold_fwd = _capcut_path(draft_dir)
    root_fwd = _capcut_path(resolved_root)
    draft_meta_info = {
        "cloud_draft_cover": False,
        "cloud_draft_sync": False,
        "cloud_package_completed_time": "",
        "draft_cloud_capcut_purchase_info": "",
        "draft_cloud_last_action_download": False,
        "draft_cloud_package_type": "",
        "draft_cloud_purchase_info": "",
        "draft_cloud_template_id": "",
        "draft_cloud_tutorial_info": "",
        "draft_cloud_videocut_purchase_info": "",
        "draft_cover": "draft_cover.jpg",
        "draft_deeplink_url": "",
        "draft_enterprise_info": {"draft_enterprise_extra": "", "draft_enterprise_id": "", "draft_enterprise_name": "", "enterprise_material": []},
        "draft_fold_path": draft_fold_fwd,
        "draft_id": draft_id,
        "draft_is_ae_produce": False,
        "draft_is_ai_packaging_used": False,
        "draft_is_ai_shorts": False,
        "draft_is_ai_translate": False,
        "draft_is_article_video_draft": False,
        "draft_is_cloud_temp_draft": False,
        "draft_is_from_deeplink": "false",
        "draft_is_invisible": False,
        "draft_is_pippit_draft": False,
        "draft_is_web_article_video": False,
        "draft_materials": [
            {"type": 0, "value": draft_mat_photos},
            {"type": 1, "value": []},
            {"type": 2, "value": []},
            {"type": 3, "value": []},
            {"type": 6, "value": [
                {
                    "create_time": now_sec,
                    "duration": audio_us,
                    "extra_info": os.path.basename(vo_abs),
                    "file_Path": _capcut_path(vo_abs),
                    "height": 0,
                    "id": _uid(),
                    "import_time": now_sec,
                    "import_time_ms": now_sec * 1000,
                    "md5": "",
                    "metetype": "music",
                    "roughcut_time_range": {"duration": audio_us, "start": 0},
                    "sub_time_range": {"duration": -1, "start": -1},
                    "type": 0,
                    "width": 0,
                }
            ]},
            {"type": 7, "value": []},
            {"type": 8, "value": []},
        ],
        "draft_materials_copied_info": [],
        "draft_name": folder_name,
        "draft_need_rename_folder": False,
        "draft_new_version": "",
        "draft_removable_storage_device": "",
        "draft_root_path": root_fwd,
        "draft_segment_extra_info": [],
        "draft_timeline_materials_size_": 0,
        "draft_type": "",
        "draft_web_article_video_enter_from": "",
        "pippit_avatar_url": "",
        "pippit_extra_info": "",
        "pippit_id": "",
        "pippit_user_name": "",
        "tm_draft_cloud_completed": "",
        "tm_draft_cloud_entry_id": -1,
        "tm_draft_cloud_modified": 0,
        "tm_draft_cloud_parent_entry_id": -1,
        "tm_draft_cloud_space_id": -1,
        "tm_draft_cloud_user_id": -1,
        "tm_draft_create": now_us,
        "tm_draft_modified": now_us,
        "tm_draft_removed": 0,
        "tm_duration": draft_content["duration"],
    }
    _atomic_json_dump(os.path.join(draft_dir, "draft_meta_info.json"), draft_meta_info)
    _atomic_json_dump(os.path.join(draft_dir, "draft_agency_config.json"), {"is_auto_agency_enabled": False, "is_auto_agency_popup": False, "is_single_agency_mode": False, "marterials": None, "use_converter": False, "video_resolution": 1080})
    _atomic_json_dump(os.path.join(draft_dir, "draft_virtual_store.json"), {"draft_materials": [], "draft_virtual_store": [{"type": 0, "value": [{"creation_time": 0, "display_name": "", "filter_type": 0, "id": "", "import_time": 0, "import_time_us": 0, "material_color_tag": "", "sort_sub_type": 0, "sort_type": 0, "subdraft_filter_type": 0}]}]})
    _atomic_json_dump(os.path.join(draft_dir, "attachment_editing.json"), {})
    _atomic_json_dump(os.path.join(draft_dir, "attachment_pc_common.json"), {})
    _atomic_json_dump(os.path.join(draft_dir, "key_value.json"), {})

    with open(os.path.join(draft_dir, "draft_settings"), "w", encoding="utf-8") as fs:
        fs.write(
            f"[General]\n"
            f"draft_create_time={now_sec}\n"
            f"draft_last_edit_time={now_sec}\n"
            f"real_edit_seconds=1\n"
            f"real_edit_keys=1\n"
            f"cloud_last_modify_platform=windows\n"
        )

    # Register in root_meta_info.json (with automatic .narracut.bak backup)
    root_entry = {
        "cloud_draft_cover": False,
        "cloud_draft_sync": False,
        "draft_cloud_last_action_download": False,
        "draft_cloud_purchase_info": "",
        "draft_cloud_template_id": "",
        "draft_cloud_tutorial_info": "",
        "draft_cloud_videocut_purchase_info": "",
        "draft_cover": f"{draft_fold_fwd}\\draft_cover.jpg",
        "draft_fold_path": draft_fold_fwd,
        "draft_id": draft_id,
        "draft_is_ai_shorts": False,
        "draft_is_cloud_temp_draft": False,
        "draft_is_infinite_canvas_draft": False,
        "draft_is_invisible": False,
        "draft_is_pippit_draft": False,
        "draft_is_web_article_video": False,
        "draft_json_file": f"{draft_fold_fwd}\\draft_content.json",
        "draft_name": folder_name,
        "draft_new_version": "",
        "draft_root_path": root_fwd,
        "draft_timeline_materials_size_": 0,
        "draft_type": "",
        "tm_draft_cloud_completed": "",
        "tm_draft_cloud_entry_id": -1,
        "tm_draft_cloud_modified": 0,
        "tm_draft_cloud_parent_entry_id": -1,
        "tm_draft_cloud_space_id": -1,
        "tm_draft_cloud_user_id": -1,
        "tm_draft_create": now_us,
        "tm_draft_modified": now_us,
        "tm_draft_removed": 0,
        "tm_duration": draft_content["duration"],
    }
    _register_in_root_meta(resolved_root, root_entry)

    receipt = {
        "project_name": project_name,
        "capcut_draft_name": folder_name,
        "draft_dir": draft_dir,
        "timeline_id": timeline_id,
        "canvas": f"{canvas_width}x{canvas_height}",
        "photo_clips": len(video_segments),
        "audio_sec": round(audio_us / 1_000_000.0, 2),
        "subtitle_segments": len(text_segments),
        "ken_burns_enabled": enable_ken_burns,
        "ken_burns_mode": ken_burns_mode if enable_ken_burns else "Statis (Tanpa Ken Burns)",
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    receipt_path = os.path.join("temp", f"{project_name}_capcut_exported.json")
    _atomic_json_dump(receipt_path, receipt)
    return receipt
