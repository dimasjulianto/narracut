"""
NarraCut Studio — Project Store, Timeline Persistence, Pre-Flight Validation & Studio Presets.
"""
import os
import json
import shutil
import hashlib
from typing import Dict, Any, List, Optional, Tuple
from PIL import Image

PRESETS_FILE = "presets.json"

DEFAULT_PRESETS: Dict[str, Dict[str, Any]] = {
    "Dokumenter Sejarah 16:9": {
        "builtin": True,
        "resolution": "1920x1080 (16:9 Full HD)",
        "bitrate": "10000 Kbps CBR (Master Studio)",
        "style_cat": "Realistis & Live-Action",
        "letterbox": "Letterbox 2:1 (Modern Streaming)",
        "vignette": True,
        "chroma": False,
        "hdr": True,
        "grain": True,
        "halation": True,
        "anime_glow": False,
        "particle": "War / Battle Embers",
        "color_grade": "Moody History / War",
        "use_sub": False,
        "sub_style": "TikTok Viral Bold",
    },
    "Shorts Viral 9:16 (Hardsub)": {
        "builtin": True,
        "resolution": "1080x1920 (9:16 Vertikal — Shorts/Reels)",
        "bitrate": "10000 Kbps CBR (Master Studio)",
        "style_cat": "Kartun / Anime / Ilustrasi",
        "letterbox": "None",
        "vignette": True,
        "chroma": False,
        "hdr": True,
        "grain": False,
        "halation": False,
        "anime_glow": True,
        "particle": "Atmospheric Dust Motes",
        "color_grade": "Vibrant Viral Pop",
        "use_sub": True,
        "sub_style": "TikTok Viral Bold",
    },
    "Kartun & Ilustrasi 2D 16:9": {
        "builtin": True,
        "resolution": "1920x1080 (16:9 Full HD)",
        "bitrate": "10000 Kbps CBR (Master Studio)",
        "style_cat": "Kartun / Anime / Ilustrasi",
        "letterbox": "Letterbox 2:1 (Modern Streaming)",
        "vignette": True,
        "chroma": False,
        "hdr": True,
        "grain": False,
        "halation": False,
        "anime_glow": True,
        "particle": "Atmospheric Dust Motes",
        "color_grade": "Vibrant Viral Pop",
        "use_sub": False,
        "sub_style": "TikTok Viral Bold",
    },
}


# ─────────────────────────── TIMELINE PERSISTENCE ──────────────────────────
def _timeline_path(project_name: str, cache_dir: str = "temp") -> str:
    return os.path.join(cache_dir, f"{project_name}_timeline.json")


def save_timeline_clips(project_name: str, clips: List[Dict[str, Any]], cache_dir: str = "temp") -> str:
    """Persist edited timeline clips atomically so manual edits survive browser/app restarts."""
    os.makedirs(cache_dir, exist_ok=True)
    path = _timeline_path(project_name, cache_dir)
    tmp = path + ".tmp"
    clean = [{k: v for k, v in c.items() if k != "preview"} for c in clips]
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def load_timeline_clips(project_name: str, cache_dir: str = "temp") -> Optional[List[Dict[str, Any]]]:
    """Load persisted timeline clips if present and valid."""
    path = _timeline_path(project_name, cache_dir)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list) and data:
            return data
    except Exception:
        pass
    return None


def delete_timeline_clips(project_name: str, cache_dir: str = "temp") -> None:
    path = _timeline_path(project_name, cache_dir)
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass


def compute_timeline_hash(
    clips: Optional[List[Dict[str, Any]]],
    vo_audio_path: Optional[str] = None,
) -> str:
    """
    Compute a deterministic 16-char SHA-256 fingerprint of the current timeline
    (filenames, start/end timings, motions, transitions) + VO audio file metadata.
    Used to prevent reusing stale _polos.mp4 renders when timeline or audio changes.
    """
    h = hashlib.sha256()
    for c in clips or []:
        rec = (
            str(c.get("filename", "")),
            round(float(c.get("start", 0.0)), 3),
            round(float(c.get("end", 0.0)), 3),
            str(c.get("motion", "")),
            str(c.get("transition", "")),
        )
        h.update(json.dumps(rec, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")

    if vo_audio_path and os.path.exists(vo_audio_path):
        try:
            st = os.stat(vo_audio_path)
            h.update(f"{os.path.basename(vo_audio_path)}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
        except Exception:
            h.update(str(vo_audio_path).encode("utf-8"))

    return h.hexdigest()[:16]


# ─────────────────────────── PRE-FLIGHT CHECK ──────────────────────────────
def preflight_check_render(
    project_name: str,
    clips: Optional[List[Dict[str, Any]]],
    image_dir: str,
    vo_audio_path: Optional[str],
    min_free_gb: float = 1.0,
) -> Tuple[bool, List[str], List[str]]:
    """
    Fast (<1s) pre-flight health check before GPU rendering.
    Returns (is_ok, errors, warnings).
    """
    errors: List[str] = []
    warnings: List[str] = []

    if not clips:
        errors.append("Timeline klip kosong. Jalankan Tahap 03 (Sinkronisasi) terlebih dahulu.")
        return False, errors, warnings

    if not vo_audio_path or not os.path.exists(vo_audio_path):
        errors.append("File audio voiceover tidak ditemukan di disk.")
    elif os.path.getsize(vo_audio_path) == 0:
        errors.append(f"File audio voiceover kosong (0 byte): {os.path.basename(vo_audio_path)}")

    # Check free disk space
    try:
        free_gb = shutil.disk_usage(os.path.abspath("output")).free / (1024 ** 3)
        if free_gb < min_free_gb:
            errors.append(f"Ruang disk tersisa hanya {free_gb:.2f} GB (minimal {min_free_gb:.1f} GB untuk render aman).")
        elif free_gb < 3.0:
            warnings.append(f"Ruang disk tinggal {free_gb:.1f} GB. Pertimbangkan membersihkan cache proyek lama.")
    except Exception:
        pass

    # Verify unique images referenced in timeline
    checked: set = set()
    missing_imgs: List[str] = []
    corrupt_imgs: List[str] = []
    low_res_count = 0

    for c in clips:
        fn = c.get("filename", "")
        if not fn or fn in checked:
            continue
        checked.add(fn)
        fp = os.path.join(image_dir, fn)
        if not os.path.exists(fp):
            missing_imgs.append(fn)
            continue
        if os.path.getsize(fp) == 0:
            corrupt_imgs.append(fn)
            continue
        try:
            with Image.open(fp) as im:
                w, h = im.size
                if min(w, h) < 480:
                    low_res_count += 1
        except Exception:
            corrupt_imgs.append(fn)

    if missing_imgs:
        errors.append(f"{len(missing_imgs)} file gambar hilang dari folder proyek (contoh: {missing_imgs[0]}).")
    if corrupt_imgs:
        errors.append(f"{len(corrupt_imgs)} file gambar rusak / tidak terbaca (contoh: {corrupt_imgs[0]}).")
    if low_res_count > 0:
        warnings.append(f"{low_res_count} gambar beresolusi rendah (<480px); hasil zoom mungkin sedikit buram.")

    low_dur = sum(1 for c in clips if float(c.get("duration", 0)) < 0.5)
    if low_dur > 0:
        warnings.append(f"{low_dur} klip berdurasi < 0.5 detik.")

    return len(errors) == 0, errors, warnings


# ─────────────────────────── STUDIO PRESETS ────────────────────────────────
def load_presets() -> Dict[str, Dict[str, Any]]:
    presets = {k: dict(v) for k, v in DEFAULT_PRESETS.items()}
    if os.path.exists(PRESETS_FILE):
        try:
            with open(PRESETS_FILE, "r", encoding="utf-8") as f:
                custom = json.load(f)
            if isinstance(custom, dict):
                for k, v in custom.items():
                    if isinstance(v, dict):
                        v_copy = dict(v)
                        v_copy["builtin"] = False
                        presets[k] = v_copy
        except Exception:
            pass
    return presets


def save_custom_preset(name: str, config: Dict[str, Any]) -> None:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Nama preset tidak boleh kosong.")
    existing: Dict[str, Any] = {}
    if os.path.exists(PRESETS_FILE):
        try:
            with open(PRESETS_FILE, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}
    cfg_clean = {k: v for k, v in config.items() if k != "builtin"}
    existing[clean_name] = cfg_clean
    with open(PRESETS_FILE, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


def delete_custom_preset(name: str) -> bool:
    if not os.path.exists(PRESETS_FILE):
        return False
    try:
        with open(PRESETS_FILE, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if name in existing:
            del existing[name]
            with open(PRESETS_FILE, "w", encoding="utf-8") as f:
                json.dump(existing, f, ensure_ascii=False, indent=2)
            return True
    except Exception:
        pass
    return False


# ─────────────────────────── STORAGE & LIFECYCLE ───────────────────────────
def _dir_size_bytes(path: str) -> int:
    if not os.path.exists(path):
        return 0
    total = 0
    try:
        for root, _, files in os.walk(path):
            for fn in files:
                fp = os.path.join(root, fn)
                if os.path.exists(fp):
                    total += os.path.getsize(fp)
    except Exception:
        pass
    return total


def get_project_disk_usage_mb(project_name: str) -> Dict[str, float]:
    """Return disk footprint in MB broken down by assets, temp, output, and total."""
    a_mb = _dir_size_bytes(os.path.join("assets", project_name)) / (1024 * 1024)
    t_mb = _dir_size_bytes(os.path.join("temp", project_name)) / (1024 * 1024)
    o_mb = _dir_size_bytes(os.path.join("output", project_name)) / (1024 * 1024)
    return {
        "assets": round(a_mb, 1),
        "temp": round(t_mb, 1),
        "output": round(o_mb, 1),
        "total": round(a_mb + t_mb + o_mb, 1),
    }


def get_total_render_cache_mb() -> float:
    """Return total size in MB of all temp/<project>/ render cache directories."""
    if not os.path.exists("temp"):
        return 0.0
    total_bytes = 0
    for item in os.listdir("temp"):
        p = os.path.join("temp", item)
        if os.path.isdir(p):
            total_bytes += _dir_size_bytes(p)
    return round(total_bytes / (1024 * 1024), 1)


def clear_all_render_caches() -> Tuple[int, float]:
    """Delete all temp/<project>/ render clip/chunk directories (preserving transcripts & timelines)."""
    if not os.path.exists("temp"):
        return 0, 0.0
    removed_dirs = 0
    freed_bytes = 0
    for item in os.listdir("temp"):
        p = os.path.join("temp", item)
        if os.path.isdir(p):
            freed_bytes += _dir_size_bytes(p)
            try:
                shutil.rmtree(p)
                removed_dirs += 1
            except Exception:
                pass
    return removed_dirs, round(freed_bytes / (1024 * 1024), 1)


def rename_project(old_name: str, new_name: str) -> Tuple[bool, str]:
    clean = "".join(c for c in new_name.strip() if c.isalnum() or c in "-_")
    if not clean:
        return False, "Nama baru tidak valid. Gunakan huruf, angka, `-` atau `_`."
    if clean == old_name:
        return False, "Nama baru sama dengan nama lama."
    dst_assets = os.path.join("assets", clean)
    if os.path.exists(dst_assets):
        return False, f"Proyek '{clean}' sudah ada."

    try:
        os.rename(os.path.join("assets", old_name), dst_assets)
        for base in ("output", "temp"):
            src = os.path.join(base, old_name)
            dst = os.path.join(base, clean)
            if os.path.exists(src) and not os.path.exists(dst):
                os.rename(src, dst)
        for suffix in ("_transcript.json", "_timeline.json", "_audio_order.json", "_capcut_guide.json", "_vo_concat.wav", "_capcut_exported.json"):
            src_f = os.path.join("temp", f"{old_name}{suffix}")
            dst_f = os.path.join("temp", f"{clean}{suffix}")
            if os.path.exists(src_f) and not os.path.exists(dst_f):
                os.rename(src_f, dst_f)
        return True, f"Proyek diubah namanya menjadi '{clean}'."
    except Exception as e:
        return False, f"Gagal mengubah nama proyek: {e}"


def delete_project(project_name: str) -> Tuple[bool, str]:
    """Delete a project's assets, temp cache, and output directory safely."""
    try:
        for path in (
            os.path.join("assets", project_name),
            os.path.join("temp", project_name),
            os.path.join("output", project_name),
        ):
            if os.path.exists(path):
                shutil.rmtree(path)
        for suffix in ("_transcript.json", "_timeline.json", "_audio_order.json", "_capcut_guide.json", "_vo_concat.wav", "_concat_list.txt", "_capcut_exported.json"):
            fp = os.path.join("temp", f"{project_name}{suffix}")
            if os.path.exists(fp):
                os.remove(fp)
        return True, f"Proyek '{project_name}' berhasil dihapus."
    except Exception as e:
        return False, f"Gagal menghapus proyek: {e}"
