import os
import shutil
import subprocess
import re
import io
import base64
from PIL import Image
from typing import List, Dict, Any, Tuple, Optional

_THUMB_CACHE: Dict[Tuple[str, float, Tuple[int, int]], str] = {}


def get_image_thumbnail_b64(image_path: str, max_size: Tuple[int, int] = (160, 90)) -> str:
    """Generate a lightweight base64 thumbnail data URI for Streamlit ImageColumn."""
    if not image_path or not os.path.exists(image_path):
        return ""
    try:
        mtime = os.path.getmtime(image_path)
        cache_key = (os.path.abspath(image_path), mtime, max_size)
        if cache_key in _THUMB_CACHE:
            return _THUMB_CACHE[cache_key]

        with Image.open(image_path) as im:
            im = im.convert("RGB")
            im.thumbnail(max_size, Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=75, optimize=True)
            b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
            data_uri = f"data:image/jpeg;base64,{b64_str}"
            _THUMB_CACHE[cache_key] = data_uri
            return data_uri
    except Exception:
        return ""


def check_ffmpeg() -> tuple[bool, str]:
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    if not ffmpeg_path or not ffprobe_path:
        return False, "FFmpeg atau FFprobe tidak ditemukan di Windows PATH."
    try:
        res = subprocess.run(["ffmpeg", "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        version_line = res.stdout.splitlines()[0] if res.stdout else "FFmpeg OK"
        return True, version_line
    except Exception as e:
        return False, f"Error: {str(e)}"


def check_nvenc() -> tuple[bool, str]:
    try:
        res = subprocess.run(["ffmpeg", "-encoders"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        if "h264_nvenc" in res.stdout:
            test_cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc=duration=0.1:size=320x180:rate=30",
                "-c:v", "h264_nvenc", "-preset", "p4", "-pix_fmt", "yuv420p",
                "-f", "null", "-"
            ]
            test_run = subprocess.run(test_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if test_run.returncode == 0:
                return True, "NVIDIA NVENC aktif (h264_nvenc)"
            return False, f"NVENC driver gagal: {test_run.stderr.strip()[:120]}"
        return False, "h264_nvenc tidak terdaftar"
    except Exception as e:
        return False, str(e)


def _register_nvidia_dlls():
    """Register CUDA 12 runtime, FFmpeg shared, and nvidia pip DLL directories on Windows."""
    if os.name != "nt":
        return
    import sys
    cuda_dir = os.environ.get("NARRACUT_CUDA_RUNTIME") or os.environ.get("NARASICUT_CUDA_RUNTIME", r"C:\AI\CUDA12_RUNTIME")
    ffmpeg_dir = os.environ.get("NARRACUT_FFMPEG_BIN") or os.environ.get("NARASICUT_FFMPEG_BIN", r"C:\AI\FFmpeg\bin")
    for extra in (cuda_dir, ffmpeg_dir):
        if os.path.isdir(extra):
            try:
                os.add_dll_directory(extra)
            except Exception:
                pass
            if extra not in os.environ.get("PATH", ""):
                os.environ["PATH"] = extra + os.pathsep + os.environ.get("PATH", "")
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


def check_cuda() -> tuple[bool, str, dict]:
    _register_nvidia_dlls()
    info = {"device": "cpu", "compute_type": "int8", "gpu_name": "CPU"}
    try:
        import ctranslate2
        cuda_types = ctranslate2.get_supported_compute_types("cuda")
        if cuda_types:
            gpu_name = "NVIDIA GPU"
            try:
                res = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if res.returncode == 0 and res.stdout.strip():
                    gpu_name = res.stdout.strip().splitlines()[0]
            except Exception:
                pass
            info["device"] = "cuda"
            info["compute_type"] = "float16" if "float16" in cuda_types else "int8_float16"
            info["gpu_name"] = gpu_name
            return True, f"CUDA OK ({gpu_name})", info
        return False, "CUDA compute types tidak tersedia", info
    except Exception as e:
        return False, f"CUDA error: {str(e)}", info


def ensure_directories():
    for d in ["assets", "temp", "output"]:
        os.makedirs(d, exist_ok=True)


def natural_sort_key(s: str):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]


def clean_image_base_name(filename: str) -> str:
    return re.sub(r'(\.jpgs?|\.jpeg|\.png|\.webp)+$', '', filename, flags=re.I).strip()


def find_project_script_content(proj_dir: str) -> str:
    if not os.path.exists(proj_dir):
        return ""
    candidates = ["naskah-vo-full.txt", "script.txt", "naskah.txt", "vo.txt"]
    for c in candidates:
        p = os.path.join(proj_dir, c)
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return f.read()
            except Exception:
                pass
    for f in os.listdir(proj_dir):
        if f.lower().endswith(".txt"):
            try:
                with open(os.path.join(proj_dir, f), "r", encoding="utf-8") as fobj:
                    return fobj.read()
            except Exception:
                pass
    return ""


def sort_images_smart(images: List[str], proj_dir: str) -> List[str]:
    if not images:
        return []
    numbered_count = sum(1 for f in images if re.match(r'^\s*\d+[\s\.\-_]', f))
    if numbered_count >= len(images) * 0.7:
        return sorted(images, key=natural_sort_key)
    script_text = find_project_script_content(proj_dir)
    if not script_text.strip():
        return sorted(images, key=natural_sort_key)
    script_lower = script_text.lower()

    def get_script_position(fn: str) -> int:
        c = clean_image_base_name(fn).lower()
        pos = script_lower.find(c[:30])
        if pos == -1:
            words = c.split()
            if len(words) >= 3:
                pos = script_lower.find(" ".join(words[:3]))
        return pos if pos != -1 else 999999

    return sorted(images, key=get_script_position)


SYSTEM_EXCLUDED_DIRS = {
    "overlays", "overlay", "stock", "templates", "fonts", "cache", "shared", "library",
    "music_library", "sfx_library", "__pycache__",
}


def get_project_created_ts(project_name: str, assets_dir: str = "assets") -> float:
    """Return directory creation timestamp (ctime on Windows) for deterministic history sorting."""
    p = os.path.join(assets_dir, project_name)
    try:
        return os.path.getctime(p)
    except Exception:
        return 0.0


def scan_projects(assets_dir: str = "assets") -> list[str]:
    """
    Scans the assets directory and returns valid user video projects
    sorted strictly by creation time descending (newest first).
    """
    if not os.path.exists(assets_dir):
        return []
    projects = []
    for item in os.listdir(assets_dir):
        p = os.path.join(assets_dir, item)
        if not os.path.isdir(p):
            continue
        item_lower = item.strip().lower()
        if item_lower.startswith((".", "_")) or item_lower in SYSTEM_EXCLUDED_DIRS:
            continue
        try:
            ctime = os.path.getctime(p)
        except Exception:
            ctime = 0.0
        projects.append((ctime, item))
    projects.sort(key=lambda x: (-x[0], x[1].lower()))
    return [name for _, name in projects]


def get_project_temp_cache_size_mb(project_name: str) -> float:
    """
    Returns the total disk space in MB used by temp/{project_name}/
    (intermediate clips, chunks, and video_combined.mp4).
    """
    if not project_name:
        return 0.0
    target_dir = os.path.join("temp", project_name)
    if not os.path.exists(target_dir):
        return 0.0
    total_bytes = 0
    try:
        for root, _, files in os.walk(target_dir):
            for f in files:
                fp = os.path.join(root, f)
                if os.path.exists(fp):
                    total_bytes += os.path.getsize(fp)
    except Exception:
        pass
    return round(total_bytes / (1024 * 1024), 1)


def delete_project_temp_cache(project_name: str) -> tuple[bool, str]:
    """
    Safely deletes intermediate render files in temp/{project_name}/
    (clips, chunks, and video_combined.mp4).
    Preserves {project_name}_transcript.json so Whisper AI transcription is never lost.
    """
    if not project_name:
        return False, "Nama proyek tidak valid."
    target_dir = os.path.join("temp", project_name)
    if not os.path.exists(target_dir):
        return True, "Cache proyek sudah bersih."
    try:
        shutil.rmtree(target_dir)
        return True, f"Cache render proyek '{project_name}' berhasil dibersihkan!"
    except Exception as e:
        return False, f"Gagal membersihkan cache: {str(e)}"


def parse_bab_image_range(filename: str) -> Tuple[int, int]:
    m = re.search(r'(\d+)\s*[-\u2013]\s*(\d+)', filename)
    if m:
        return int(m.group(1)), int(m.group(2))
    return 0, 0


def _parse_bab_num(filename: str) -> int:
    m = re.search(r'bab\s*(\d+)', filename, re.IGNORECASE)
    return int(m.group(1)) if m else 0


def get_project_assets(project_name: str, assets_dir: str = "assets") -> dict:
    proj_dir = os.path.join(assets_dir, project_name)
    img_dir = os.path.join(proj_dir, "image")
    audio_dir = os.path.join(proj_dir, "audio")

    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(audio_dir, exist_ok=True)

    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    raw_images = []
    if os.path.exists(img_dir):
        for f in os.listdir(img_dir):
            if any(f.lower().endswith(ext) for ext in valid_exts):
                raw_images.append(f)

    images = sort_images_smart(raw_images, proj_dir)

    audio_exts = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
    all_audio_files: List[str] = []
    bab_candidates: List[dict] = []
    non_bab_vo: Optional[str] = None

    if os.path.exists(audio_dir):
        for f in sorted(os.listdir(audio_dir), key=natural_sort_key):
            ext = os.path.splitext(f)[1].lower()
            if ext not in audio_exts:
                continue
            all_audio_files.append(f)
            f_lower = f.lower()
            if "bgm" in f_lower or "music" in f_lower or "backsound" in f_lower:
                continue
            bab_m = re.search(r'bab\s*(\d+)', f_lower)
            if bab_m:
                bab_num = int(bab_m.group(1))
                img_start, img_end = parse_bab_image_range(f)
                bab_candidates.append({
                    "path": os.path.join(audio_dir, f),
                    "bab_num": bab_num,
                    "img_start": img_start,
                    "img_end": img_end,
                    "filename": f,
                })
            elif non_bab_vo is None:
                non_bab_vo = f

    is_multi_bab = len(bab_candidates) > 1

    if is_multi_bab:
        bab_candidates.sort(key=lambda x: x["bab_num"])
        vo_bab_files = bab_candidates
        vo_file_path = bab_candidates[0]["path"]
    else:
        vo_bab_files = bab_candidates
        if bab_candidates:
            vo_file_path = bab_candidates[0]["path"]
        elif non_bab_vo:
            vo_file_path = os.path.join(audio_dir, non_bab_vo)
        else:
            vo_file_path = None
            for f in all_audio_files:
                vo_file_path = os.path.join(audio_dir, f)
                break

    return {
        "project_name": project_name,
        "proj_dir": proj_dir,
        "image_dir": img_dir,
        "audio_dir": audio_dir,
        "images": images,
        "vo_file": vo_file_path,
        "all_audio": all_audio_files,
        "has_script": bool(find_project_script_content(proj_dir).strip()),
        "is_multi_bab": is_multi_bab,
        "vo_bab_files": vo_bab_files,
    }


def concat_bab_audio_files(bab_files: List[dict], project_name: str, cache_dir: str = "temp") -> str:
    os.makedirs(cache_dir, exist_ok=True)
    output_path = os.path.join(cache_dir, f"{project_name}_vo_concat.wav")
    list_file = os.path.join(cache_dir, f"{project_name}_concat_list.txt")
    with open(list_file, "w", encoding="utf-8") as lf:
        for bab in bab_files:
            abs_path = os.path.abspath(bab["path"]).replace("\\", "/")
            safe_path = abs_path.replace("'", "\\'")
            lf.write(f"file '{safe_path}'\n")
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-ar", "44100", "-ac", "1", output_path]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg concat gagal:\n{result.stderr[-500:]}")
    return output_path


def auto_number_project_images(project_name: str, assets_dir: str = "assets") -> Tuple[bool, str]:
    proj_dir = os.path.join(assets_dir, project_name)
    img_dir = os.path.join(proj_dir, "image")
    if not os.path.exists(img_dir):
        return False, "Folder image tidak ditemukan."
    script_text = find_project_script_content(proj_dir)
    if not script_text.strip():
        return False, "File naskah (.txt) tidak ditemukan di folder proyek."
    script_lower = script_text.lower()
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    all_files = [f for f in os.listdir(img_dir) if any(f.lower().endswith(e) for e in valid_exts)]
    if not all_files:
        return False, "Tidak ada file gambar."

    def get_pos_and_clean_title(fn: str) -> Tuple[int, str]:
        c = clean_image_base_name(fn)
        c_no_num = re.sub(r'^\s*\d{1,4}\.[\s]+', '', c).strip()
        pos = script_lower.find(c_no_num.lower()[:30])
        if pos == -1:
            words = c_no_num.lower().split()
            if len(words) >= 3:
                pos = script_lower.find(" ".join(words[:3]))
        return (pos if pos != -1 else 999999), c_no_num

    mapped = [(pos, fn, clean) for fn in all_files for pos, clean in [get_pos_and_clean_title(fn)]]
    mapped.sort(key=lambda x: x[0])

    abs_img_dir = os.path.abspath(img_dir)
    win_prefix = "\\\\?\\" if os.name == "nt" and not abs_img_dir.startswith("\\\\?\\") else ""
    safe_dir = f"{win_prefix}{abs_img_dir}"

    renamed_count = 0
    temp_map = []
    for idx, (pos, old_name, sentence) in enumerate(mapped, 1):
        old_path = os.path.join(safe_dir, old_name)
        temp_name = f"__temp_narasi_{idx:04d}__.tmp"
        temp_path = os.path.join(safe_dir, temp_name)
        try:
            os.rename(old_path, temp_path)
            temp_map.append((idx, temp_path, sentence))
        except Exception as e:
            print(f"Error temp rename {old_name}: {e}")

    for idx, temp_path, sentence in temp_map:
        safe_sentence = re.sub(r'[\\/*?:"<>|]', " ", sentence).strip()
        safe_sentence = re.sub(r'\s+', " ", safe_sentence)[:120].strip()
        final_filename = f"{idx:03d}. {safe_sentence}.jpg"
        final_path = os.path.join(safe_dir, final_filename)
        try:
            os.rename(temp_path, final_path)
            renamed_count += 1
        except Exception as e:
            print(f"Error rename: {e}")

    return True, f"Berhasil standarisasi {renamed_count} file gambar."


# ---------------------------------------------------------------------------
# Audio reorder helpers (for custom UI ordering)
# ---------------------------------------------------------------------------

def get_audio_order_cache_path(project_name: str, cache_dir: str = "temp") -> str:
    return os.path.join(cache_dir, f"{project_name}_audio_order.json")


def save_audio_order(project_name: str, ordered_files: List[str], cache_dir: str = "temp"):
    import json
    os.makedirs(cache_dir, exist_ok=True)
    path = get_audio_order_cache_path(project_name, cache_dir)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"order": ordered_files}, f, ensure_ascii=False)


def load_audio_order(project_name: str, cache_dir: str = "temp") -> Optional[List[str]]:
    import json
    path = get_audio_order_cache_path(project_name, cache_dir)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("order")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# CapCut Editing Guide helpers
# ---------------------------------------------------------------------------

def get_capcut_guide_cache_path(project_name: str, cache_dir: str = "temp") -> str:
    return os.path.join(cache_dir, f"{project_name}_capcut_guide.json")


def save_capcut_guide(project_name: str, guide_rows: list, cache_dir: str = "temp"):
    import json
    os.makedirs(cache_dir, exist_ok=True)
    path = get_capcut_guide_cache_path(project_name, cache_dir)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(guide_rows, f, ensure_ascii=False, indent=2)


def load_capcut_guide(project_name: str, cache_dir: str = "temp") -> Optional[list]:
    import json
    path = get_capcut_guide_cache_path(project_name, cache_dir)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def export_capcut_guide_markdown(project_name: str, guide_rows: list, assets_dir: str = "assets") -> str:
    """
    Export CapCut guide to panduan-capcut.md in assets/<project_name>/
    directly beside audio/ and image/ folders.
    """
    proj_dir = os.path.join(assets_dir, project_name)
    os.makedirs(proj_dir, exist_ok=True)
    md_path = os.path.join(proj_dir, "panduan-capcut.md")

    done_count = sum(1 for r in guide_rows if r.get("done"))
    total_count = len(guide_rows)

    lines = [
        f"# PANDUAN EDITING MANUAL CAPCUT PC",
        f"**Proyek:** `{project_name}`  ",
        f"**Total Arahan Terjadwal (Berjarak):** {total_count} Titik | **Status Selesai:** {done_count}/{total_count} ({int(done_count/total_count*100) if total_count else 0}%)",
        "",
        "> Arahan ini sudah disaring otomatis dari transkrip narasi agar tidak menumpuk dan bebas kata sambung. Gunakan sebagai titik sisipan teks data, lower-third babak, serta foto arsip/B-roll di CapCut.",
        "",
        "---",
        "",
        "## Tabel Arahan Timeline CapCut",
        "",
        "| MENIT | JENIS AKSI | TEKS OVERLAY | KATA KUNCI GOOGLE FOTO ASLI | CAPTION FOTO | CUPLIKAN NARASI | GAMBAR AKTIF | SELESAI |",
        "| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :---: |",
    ]

    photo_keywords = []

    for r in guide_rows:
        ts = r.get("menit") or r.get("timestamp", "00:00")
        jenis = (r.get("jenis_aksi") or "Arahan Visual").replace("|", "-").strip()
        img = r.get("gambar", "")
        ov = (r.get("teks_overlay") or "").replace("|", "-").strip()
        kw = (r.get("keyword_foto_asli") or r.get("foto_dokumenter") or "").replace("|", "-").strip()
        cp = (r.get("teks_caption_foto") or r.get("infografis") or "").replace("|", "-").strip()
        nar = (r.get("cuplikan_narasi") or "").replace("|", "-").strip()
        done_mark = "[x] SELESAI" if r.get("done") else "[ ] PENDING"

        lines.append(
            f"| **{ts}** | {jenis} | {ov if ov else '-'} | {kw if kw else '-'} | {cp if cp else '-'} | {nar if nar else '-'} | `{img}` | {done_mark} |"
        )

        if kw and kw != "-":
            photo_keywords.append(f"- **[{ts}]** `{kw}` — *{cp if cp else 'Sisipkan foto arsip'}*")

    if photo_keywords:
        lines.extend([
            "",
            "---",
            "",
            "## Daftar Kata Kunci Pencarian Google Images (Copy-Paste Cepat)",
            "",
            *photo_keywords,
        ])

    lines.append("")
    content = "\n".join(lines)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(content)

    return md_path


def auto_generate_capcut_guide(
    clips: List[Dict[str, Any]],
    transcript_data: Optional[Dict[str, Any]] = None,
    project_name: str = "",
    pacing: str = "seimbang",
    chapters_text: str = "",
) -> List[Dict[str, Any]]:
    """
    Delegate smart CapCut editing guide generation to engine.narrative_nlp.
    Produces spaced, non-consecutive, stopword-clean recommendations.
    """
    from engine.narrative_nlp import generate_smart_capcut_guide
    return generate_smart_capcut_guide(
        clips=clips,
        transcript_data=transcript_data,
        project_name=project_name,
        pacing=pacing,
        chapters_text=chapters_text,
    )
