import os
import math
import json
import time
import subprocess
import shutil
import threading
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Callable, Optional, Union
from engine.video_effects import (
    build_zoompan_filter,
    build_cinematic_post_filter,
    compute_subpixel_motion_params
)
from engine.project_store import compute_timeline_hash

TRANSITION_DURATION = 0.35  # seconds

def run_ffmpeg_command(cmd: List[str]) -> tuple[bool, str]:
    """Run FFmpeg subprocess safely and capture output."""
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return True, res.stdout
    except subprocess.CalledProcessError as e:
        err_msg = e.stderr if e.stderr else str(e)
        return False, err_msg


def _run_ffmpeg_with_progress(
    cmd: List[str],
    total_duration: float,
    label: str,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    pct_start: float = 0.0,
    pct_end: float = 1.0,
) -> tuple[bool, str]:
    """
    Execute an FFmpeg command with `-progress pipe:1 -nostats` injected before the output path
    and stream real-time out_time_us / speed / fps updates to progress_callback.
    Drains stderr in a background daemon thread to prevent OS pipe deadlocks.
    """
    if len(cmd) < 2:
        return False, "FFmpeg command tidak valid"

    full_cmd = list(cmd[:-1]) + ["-progress", "pipe:1", "-nostats", cmd[-1]]
    stderr_chunks: List[str] = []
    safe_dur = max(0.5, float(total_duration or 1.0))

    try:
        proc = subprocess.Popen(
            full_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        def _drain_err() -> None:
            if proc.stderr:
                for el in proc.stderr:
                    stderr_chunks.append(el)

        t_err = threading.Thread(target=_drain_err, daemon=True)
        t_err.start()

        cur_speed = ""
        cur_fps = ""
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.strip()
            if line.startswith("speed="):
                val = line.split("=", 1)[1].strip()
                if val and val != "N/A":
                    cur_speed = val
            elif line.startswith("fps="):
                val = line.split("=", 1)[1].strip()
                if val and val not in ("0", "0.0", "N/A"):
                    cur_fps = val
            elif line.startswith("out_time_us="):
                try:
                    us = int(line.split("=", 1)[1].strip())
                    if us < 0:
                        continue
                    curr_sec = us / 1_000_000.0
                    frac = min(0.99, max(0.0, curr_sec / safe_dur))
                    mapped = pct_start + frac * (pct_end - pct_start)
                    if progress_callback:
                        extra = []
                        if cur_speed:
                            extra.append(cur_speed)
                        if cur_fps:
                            extra.append(f"{cur_fps} fps")
                        extra_str = f" · {' · '.join(extra)}" if extra else ""
                        progress_callback(
                            f"{label}: {curr_sec:.1f}s / {safe_dur:.1f}s ({frac * 100:.0f}%){extra_str}",
                            mapped,
                        )
                except Exception:
                    pass

        proc.wait()
        t_err.join(timeout=2.0)
        err_text = "".join(stderr_chunks).strip()
        return proc.returncode == 0, err_text
    except Exception as ex:
        return False, str(ex)


def can_reuse_polos_video(
    polos_path: Optional[str],
    target_w: int,
    target_h: int,
    timeline_hash: str,
) -> bool:
    """
    Verify whether an existing _polos.mp4 can be safely reused.
    Requires file presence, exact resolution match, AND exact timeline_hash match
    so stale renders from old/broken timelines are never recycled.
    """
    if not polos_path or not os.path.exists(polos_path) or os.path.getsize(polos_path) == 0:
        return False
    dir_name = os.path.dirname(polos_path)
    base_name = os.path.splitext(os.path.basename(polos_path))[0].replace("_polos", "").replace("_cinematic", "")
    meta_json = os.path.join(dir_name, f"{base_name}_render_meta.json")
    if not os.path.exists(meta_json):
        return False
    try:
        with open(meta_json, "r", encoding="utf-8") as f:
            d = json.load(f)
        return (
            int(d.get("target_w", 0)) == int(target_w)
            and int(d.get("target_h", 0)) == int(target_h)
            and bool(timeline_hash)
            and d.get("timeline_hash") == timeline_hash
        )
    except Exception:
        return False


def get_video_stream_meta(video_path: str) -> tuple[int, int, int]:
    """
    Returns (width, height, bitrate_kbps) from companion _render_meta.json or ffprobe.
    Defaults to (1920, 1080, 10000).
    """
    default_w, default_h, default_br = 1920, 1080, 10000
    if not os.path.exists(video_path):
        return default_w, default_h, default_br

    # 1. Try reading companion _render_meta.json first
    dir_name = os.path.dirname(video_path)
    base_name = os.path.splitext(os.path.basename(video_path))[0].replace("_polos", "").replace("_cinematic", "")
    meta_json = os.path.join(dir_name, f"{base_name}_render_meta.json")
    if os.path.exists(meta_json):
        try:
            with open(meta_json, "r", encoding="utf-8") as f:
                d = json.load(f)
                return int(d.get("target_w", default_w)), int(d.get("target_h", default_h)), int(d.get("bitrate_kbps", default_br))
        except Exception:
            pass

    # 2. Probe with ffprobe
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,bit_rate",
            "-of", "json",
            video_path
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=4.0)
        info = json.loads(res.stdout)
        stream = info.get("streams", [{}])[0]
        w = int(stream.get("width", default_w))
        h = int(stream.get("height", default_h))
        br_raw = stream.get("bit_rate")
        br = int(int(br_raw) / 1000) if br_raw and str(br_raw).isdigit() else default_br
        return w, h, br
    except Exception:
        return default_w, default_h, default_br


def get_media_duration(file_path: str) -> float:
    """
    Probes media file duration in seconds using ffprobe.
    Returns 0.0 on failure or missing file.
    """
    if not file_path or not os.path.exists(file_path):
        return 0.0
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            file_path
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5.0)
        return max(0.0, float(res.stdout.strip()))
    except Exception:
        return 0.0


def render_single_clip(
    image_path: str,
    motion_type: str,
    duration_sec: float,
    output_path: str,
    use_nvenc: bool = True,
    fps: int = 30,
    target_w: int = 1920,
    target_h: int = 1080,
    bitrate_kbps: int = 10000,
    rate_control: str = "cbr"
) -> bool:
    """
    Render a single image with 100% smooth subpixel Ken Burns motion effect to MP4.
    Clean Master format (no post-processing filters applied here).
    Uses OpenCV floating-point bicubic subpixel transformation (anti-jitter, zero integer crop stepping)
    streamed directly into hardware NVENC (with automatic libx264 CPU fallback).
    Supports customizable resolution (1920x1080, 1920x816 2.35:1, or 1920x960 2:1) and CBR bitrate.
    """
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(image_path):
        print(f"File gambar tidak ditemukan: {image_path}")
        return False

    # Read image safely with unicode path support on Windows
    try:
        raw_bytes = np.fromfile(image_path, dtype=np.uint8)
        img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    except Exception as e:
        img = None

    if img is None:
        print(f"Gagal membaca gambar: {image_path}")
        return False

    # Cover-fit to canvas using Lanczos resampler
    ih, iw = img.shape[:2]
    target_aspect = target_w / target_h
    img_aspect = iw / ih

    if img_aspect > target_aspect:
        new_w = int(round(ih * target_aspect))
        start_x = max(0, (iw - new_w) // 2)
        cropped = img[:, start_x:start_x + new_w]
    else:
        new_h = int(round(iw / target_aspect))
        start_y = max(0, (ih - new_h) // 2)
        cropped = img[start_y:start_y + new_h, :]

    base_frame = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    # Compute continuous monotonic motion parameters
    s0, s1, tx0, tx1, ty0, ty1 = compute_subpixel_motion_params(
        motion_type, duration_sec, target_w=target_w, target_h=target_h
    )

    num_frames = max(1, int(math.ceil(duration_sec * fps)))
    frame_buf = np.empty((target_h, target_w, 3), dtype=np.uint8)
    frame_view = memoryview(frame_buf)
    M = np.zeros((2, 3), dtype=np.float32)

    def _stream_and_encode(encoder_name: str, preset_args: List[str]) -> bool:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{target_w}x{target_h}",
            "-pix_fmt", "bgr24",
            "-r", str(fps),
            "-i", "-",
            "-c:v", encoder_name,
            *preset_args,
            "-pix_fmt", "yuv420p",
            output_path
        ]
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=target_w * target_h * 3,
            )
            denom = max(1, num_frames - 1)
            for i in range(num_frames):
                t = i / denom
                P = t * t * (3.0 - 2.0 * t)
                s = s0 + (s1 - s0) * P
                M[0, 0] = s
                M[1, 1] = s
                M[0, 2] = tx0 + (tx1 - tx0) * P
                M[1, 2] = ty0 + (ty1 - ty0) * P
                cv2.warpAffine(base_frame, M, (target_w, target_h), dst=frame_buf, flags=cv2.INTER_LINEAR)
                proc.stdin.write(frame_view)

            proc.stdin.close()
            _, _ = proc.communicate()
            return proc.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 0
        except Exception as ex:
            print(f"Error streaming to {encoder_name}: {ex}")
            if proc and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
            return False

    # 1. Try NVENC first if requested (fast p3 + spatial-aq tuned for RTX Turing/Ampere+)
    if use_nvenc:
        p_args = ["-preset", "p3", "-spatial-aq", "1"]
        if rate_control.lower() == "cbr":
            p_args.extend(["-rc", "cbr", "-b:v", f"{bitrate_kbps}k", "-minrate", f"{bitrate_kbps}k", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{bitrate_kbps*2}k"])
        ok = _stream_and_encode("h264_nvenc", p_args)
        if ok:
            return True
        print("NVENC single clip subpixel failed, falling back to libx264 CPU...")

    # 2. CPU fallback
    p_args_cpu = ["-preset", "veryfast"]
    if rate_control.lower() == "cbr":
        p_args_cpu.extend(["-b:v", f"{bitrate_kbps}k", "-minrate", f"{bitrate_kbps}k", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{bitrate_kbps*2}k"])
    else:
        p_args_cpu.extend(["-crf", "18"])
    ok = _stream_and_encode("libx264", p_args_cpu)
    return ok

def render_chunk(
    clip_video_paths: List[str],
    target_durations: List[float],
    transitions: List[str],
    output_chunk_path: str,
    use_nvenc: bool = True,
    bitrate_kbps: int = 10000,
    rate_control: str = "cbr"
) -> bool:
    """
    Render a batch of clips (e.g. 15 clips) with transitions (xfade) into a single chunk MP4.
    Offsets are calculated with exact transition overlap compensation to eliminate drift.
    Encodes with matching CBR bitrate to maintain studio master consistency.
    """
    os.makedirs(os.path.dirname(output_chunk_path), exist_ok=True)
    num_clips = len(clip_video_paths)
    if num_clips == 0:
        return False
    
    # If chunk has only 1 clip, simply copy or re-encode
    if num_clips == 1:
        shutil.copy2(clip_video_paths[0], output_chunk_path)
        return True

    inputs = []
    for p in clip_video_paths:
        if use_nvenc:
            inputs.extend(["-hwaccel", "cuda", "-i", p])
        else:
            inputs.extend(["-i", p])

    # Build xfade filter complex
    filter_chains = []
    current_stream = "[0:v]"
    current_offset = 0.0

    for i in range(num_clips - 1):
        next_stream = f"[{i+1}:v]"
        out_stream = f"[v{i+1}]" if i < num_clips - 2 else "[vout]"
        
        # Target duration of clip i determines the exact transition start offset
        clip_target_dur = target_durations[i]
        current_offset += clip_target_dur

        trans_type = transitions[i]
        if not trans_type or trans_type.lower() == "none":
            trans_type = "fade"

        # Apply xfade
        filter_chains.append(
            f"{current_stream}{next_stream}xfade=transition={trans_type}:duration={TRANSITION_DURATION}:offset={current_offset:.3f}{out_stream}"
        )
        current_stream = out_stream

    filter_complex_str = "; ".join(filter_chains)

    encoder = "h264_nvenc" if use_nvenc else "libx264"
    if use_nvenc:
        preset_arg = ["-preset", "p3", "-spatial-aq", "1"]
        if rate_control.lower() == "cbr":
            preset_arg.extend(["-rc", "cbr", "-b:v", f"{bitrate_kbps}k", "-minrate", f"{bitrate_kbps}k", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{bitrate_kbps*2}k"])
    else:
        preset_arg = ["-preset", "veryfast"]
        if rate_control.lower() == "cbr":
            preset_arg.extend(["-b:v", f"{bitrate_kbps}k", "-minrate", f"{bitrate_kbps}k", "-maxrate", f"{bitrate_kbps}k", "-bufsize", f"{bitrate_kbps*2}k"])
        else:
            preset_arg.extend(["-crf", "18"])

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        *inputs,
        "-filter_complex", filter_complex_str,
        "-map", "[vout]",
        "-c:v", encoder,
        *preset_arg,
        "-pix_fmt", "yuv420p",
        output_chunk_path
    ]

    ok, err = run_ffmpeg_command(cmd)
    if not ok and use_nvenc:
        sw_inputs = []
        for p in clip_video_paths:
            sw_inputs.extend(["-i", p])
        cmd_sw_nv = [
            "ffmpeg", "-y", "-loglevel", "error",
            *sw_inputs,
            "-filter_complex", filter_complex_str,
            "-map", "[vout]",
            "-c:v", "h264_nvenc",
            *preset_arg,
            "-pix_fmt", "yuv420p",
            output_chunk_path
        ]
        ok, err = run_ffmpeg_command(cmd_sw_nv)
    if not ok and use_nvenc:
        print(f"NVENC chunk render failed ({err[:160]}), trying CPU fallback...")
        sw_inputs = []
        for p in clip_video_paths:
            sw_inputs.extend(["-i", p])
        cmd_cpu = [
            "ffmpeg", "-y", "-loglevel", "error",
            *sw_inputs,
            "-filter_complex", filter_complex_str,
            "-map", "[vout]",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-b:v", f"{bitrate_kbps}k",
            "-minrate", f"{bitrate_kbps}k",
            "-maxrate", f"{bitrate_kbps}k",
            "-bufsize", f"{bitrate_kbps*2}k",
            "-pix_fmt", "yuv420p",
            output_chunk_path
        ]
        ok, err = run_ffmpeg_command(cmd_cpu)

    # Duration integrity check
    if ok and os.path.exists(output_chunk_path):
        actual_dur = get_media_duration(output_chunk_path)
        expected_dur = sum(target_durations)
        if actual_dur > 0 and abs(actual_dur - expected_dur) > 1.2:
            print(f"WARNING: Chunk duration mismatch ({output_chunk_path}): expected {expected_dur:.2f}s, got {actual_dur:.2f}s!")

    return ok


def render_project_video(
    project_name: str,
    clips: List[Dict[str, Any]],
    image_dir: str,
    vo_audio_path: str,
    output_path: Optional[str] = None,
    batch_size: int = 15,
    use_nvenc: bool = True,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    enable_vignette: bool = False,
    enable_grain: bool = False,
    enable_color_grade: bool = True,
    target_resolution: str = "1920x1080",
    bitrate_kbps: int = 10000,
    rate_control: str = "cbr",
    # Parameter legacy dipertahankan agar tidak error jika dipanggil kode lama
    bgm_audio_path: Optional[str] = None,
    sfx_dir: Optional[str] = None,
    overlays: Optional[List[Dict[str, Any]]] = None,
    **kwargs
) -> str:
    """
    Main orchestration engine — TAHAP 1: RENDER VIDEO POLOS (BASE MASTER):
    1. Render single clips dengan efek Ken Burns & kompensasi overlap xfade.
    2. Render batch clips ke dalam chunk video (15 klip per chunk).
    3. Concat demuxer untuk menggabungkan seluruh chunk video.
    4. Multiplexing audio VO murni (tanpa SFX & BGM) dengan standar YouTube (-14 LUFS).
    5. Menghasilkan file video master polos: output/{project_name}_polos.mp4.
    Supports 1920x1080, 1920x816 (2.35:1 CinemaScope), 1920x960 (2:1 Widescreen), or 1080x1920 (9:16) and constant bitrate (CBR).
    """
    if not clips:
        raise ValueError("Tidak ada klip untuk dirender.")

    # Parse target resolution
    target_w, target_h = 1920, 1080
    res_str = str(target_resolution or "1920x1080").lower().strip()
    if "x" in res_str:
        try:
            parts = res_str.split("x")
            target_w = int(parts[0].strip())
            target_h = int(parts[1].strip())
        except Exception:
            target_w, target_h = 1920, 1080

    temp_proj = os.path.join("temp", project_name)
    clips_dir = os.path.join(temp_proj, "clips")
    chunks_dir = os.path.join(temp_proj, "chunks")
    os.makedirs(clips_dir, exist_ok=True)
    os.makedirs(chunks_dir, exist_ok=True)
    os.makedirs("output", exist_ok=True)

    total_clips = len(clips)
    clip_video_paths = []

    # Calculate total duration
    total_timeline_duration = clips[-1]["end"]

    # --- Phase 1: Render Individual Clips (3x Parallel GPU NVENC Workers) ---
    if progress_callback:
        progress_callback(f"Memulai rendering klip gambar ({target_w}x{target_h} @ {bitrate_kbps}k CBR · {'NVENC GPU' if use_nvenc else 'CPU'})...", 0.05)

    tasks_to_render = []
    for idx, clip in enumerate(clips):
        img_file = os.path.join(image_dir, clip["filename"])
        clip_out = os.path.join(clips_dir, f"clip_{idx:04d}.mp4")
        meta_out = os.path.join(clips_dir, f"clip_{idx:04d}.meta")
        clip_video_paths.append(clip_out)

        is_chunk_end = ((idx + 1) % batch_size == 0) or (idx == total_clips - 1)
        target_dur = clip["duration"]
        has_transition = not is_chunk_end
        rendered_dur = target_dur + (TRANSITION_DURATION if has_transition else 0.0)

        motion = clip.get("motion", "Cinematic Zoom In (Center)")
        meta_info = {
            "img": os.path.basename(img_file),
            "mtime": os.path.getmtime(img_file) if os.path.exists(img_file) else 0,
            "motion": motion,
            "duration": round(rendered_dur, 3),
            "engine": "subpixel_v2",
            "resolution": f"{target_w}x{target_h}",
            "bitrate": bitrate_kbps,
            "rc": rate_control,
        }

        need_render = True
        if os.path.exists(clip_out) and os.path.getsize(clip_out) > 0 and os.path.exists(meta_out):
            try:
                with open(meta_out, "r", encoding="utf-8") as mf:
                    if json.load(mf) == meta_info:
                        need_render = False
            except Exception:
                need_render = True

        if need_render:
            tasks_to_render.append((idx, clip["filename"], img_file, motion, rendered_dur, clip_out, meta_out, meta_info))

    completed_count = total_clips - len(tasks_to_render)
    newly_rendered = 0
    clip_phase_start = time.monotonic()
    if tasks_to_render:
        # 6 concurrent NVENC sessions maximizes RTX 2060 (6GB VRAM) encoder throughput safely without VRAM OOM
        cpu_cnt = os.cpu_count() or 8
        max_workers = min(6, max(4, cpu_cnt // 2)) if use_nvenc else min(6, max(2, cpu_cnt // 2))

        def _render_job(job):
            j_idx, j_fname, j_img, j_motion, j_dur, j_out, j_meta, j_info = job
            ok = render_single_clip(
                image_path=j_img,
                motion_type=j_motion,
                duration_sec=j_dur,
                output_path=j_out,
                use_nvenc=use_nvenc,
                target_w=target_w,
                target_h=target_h,
                bitrate_kbps=bitrate_kbps,
                rate_control=rate_control,
            )
            if not ok:
                raise RuntimeError(f"Gagal merender klip #{j_idx + 1} ({j_fname}).")
            try:
                with open(j_meta, "w", encoding="utf-8") as mf:
                    json.dump(j_info, mf)
            except Exception:
                pass
            return j_fname

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_render_job, job) for job in tasks_to_render]
            for fut in as_completed(futures):
                done_fname = fut.result()
                completed_count += 1
                newly_rendered += 1
                if progress_callback:
                    el = max(0.1, time.monotonic() - clip_phase_start)
                    rate = newly_rendered / el
                    progress = 0.05 + 0.50 * (completed_count / total_clips)
                    short_fn = done_fname[:46] + ("…" if len(done_fname) > 46 else "")
                    progress_callback(
                        f"Merender klip ({max_workers}x {'GPU' if use_nvenc else 'CPU'}): "
                        f"{completed_count}/{total_clips} · {rate:.1f} klip/dtk · {short_fn}",
                        progress,
                    )
    elif progress_callback:
        progress_callback(f"Semua {total_clips} klip ditemukan di cache — melewati fase render klip.", 0.55)

    # --- Phase 2: Render Batch Chunks (Parallel 4x GPU NVENC + CUDA Decode) ---
    chunk_files = []
    chunk_groups = []
    for i in range(0, total_clips, batch_size):
        chunk_groups.append((i, clips[i:i + batch_size], clip_video_paths[i:i + batch_size]))

    num_chunks = len(chunk_groups)
    for c_idx in range(num_chunks):
        chunk_files.append(os.path.join(chunks_dir, f"chunk_{c_idx:03d}.mp4"))

    chunk_workers = min(3, num_chunks) if (use_nvenc and num_chunks > 1) else (min(2, num_chunks) if num_chunks > 1 else 1)
    if progress_callback:
        progress_callback(f"Menggabungkan klip ke dalam {num_chunks} chunks ({chunk_workers}x GPU NVENC+CUDA)...", 0.55)

    def _chunk_job(c_idx: int, c_clips: List[Dict[str, Any]], c_paths: List[str]) -> int:
        chunk_out = chunk_files[c_idx]
        c_durations = [c["duration"] for c in c_clips]
        c_transitions = [c.get("transition", "fade") for c in c_clips]
        ok = render_chunk(
            clip_video_paths=c_paths,
            target_durations=c_durations,
            transitions=c_transitions,
            output_chunk_path=chunk_out,
            use_nvenc=use_nvenc,
            bitrate_kbps=bitrate_kbps,
            rate_control=rate_control,
        )
        if not ok:
            raise RuntimeError(f"Gagal merender chunk #{c_idx + 1}.")
        actual_chk_dur = get_media_duration(chunk_out)
        expected_chk_dur = sum(c_durations)
        tol_chk = max(2.0, len(c_clips) * 0.06)
        if actual_chk_dur > 0 and abs(actual_chk_dur - expected_chk_dur) > tol_chk:
            raise RuntimeError(
                f"Validasi durasi chunk #{c_idx + 1} gagal! "
                f"Aktual: {actual_chk_dur:.2f}s, diharapkan: {expected_chk_dur:.2f}s."
            )
        return c_idx

    chunks_done = 0
    with ThreadPoolExecutor(max_workers=chunk_workers) as chunk_exec:
        cfuts = [
            chunk_exec.submit(_chunk_job, c_idx, c_clips, c_paths)
            for c_idx, (_, c_clips, c_paths) in enumerate(chunk_groups)
        ]
        for cfut in as_completed(cfuts):
            cfut.result()
            chunks_done += 1
            if progress_callback:
                progress = 0.55 + 0.20 * (chunks_done / num_chunks)
                progress_callback(f"Merender batch chunk ({chunk_workers}x GPU): {chunks_done}/{num_chunks}", progress)

    # --- Phase 3: Concat Demuxer to Join Chunks ---
    if progress_callback:
        progress_callback("Menggabungkan semua chunk video (FFmpeg concat demuxer)...", 0.76)

    concat_list_path = os.path.join(temp_proj, "concat_list.txt")
    with open(concat_list_path, "w", encoding="utf-8") as f:
        for chk in chunk_files:
            clean_path = os.path.abspath(chk).replace("\\", "/")
            f.write(f"file '{clean_path}'\n")

    combined_video_path = os.path.join(temp_proj, "video_combined.mp4")
    concat_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat",
        "-safe", "0",
        "-i", concat_list_path,
        "-c", "copy",
        combined_video_path
    ]
    ok, err = run_ffmpeg_command(concat_cmd)
    if not ok:
        raise RuntimeError(f"Gagal menggabungkan chunk video: {err}")

    actual_comb_dur = get_media_duration(combined_video_path)
    expected_comb_dur = sum(float(c.get("duration", 0)) for c in clips)
    comb_tol = max(3.0, total_clips * 0.04, expected_comb_dur * 0.01)
    if actual_comb_dur > 0 and abs(actual_comb_dur - expected_comb_dur) > comb_tol:
        raise RuntimeError(
            f"Validasi total durasi video gabungan gagal! "
            f"Durasi aktual: {actual_comb_dur:.2f}s, diharapkan: {expected_comb_dur:.2f}s (toleransi ±{comb_tol:.1f}s)."
        )

    # --- Phase 4: Audio Multiplexing (Voiceover Bersih Saja, Tanpa SFX & BGM) ---
    if progress_callback:
        progress_callback("Menyiapkan normalisasi audio VO (-14 LUFS YouTube standard)...", 0.80)

    final_output_path = output_path or os.path.join("output", project_name, f"{project_name}_polos.mp4")
    os.makedirs(os.path.dirname(final_output_path), exist_ok=True)

    # Save render metadata JSON (including timeline_hash) for Stage 2 & Auto-Pilot cache validation
    tl_hash = kwargs.get("timeline_hash") or compute_timeline_hash(clips, vo_audio_path)
    meta_json_path = os.path.join(os.path.dirname(final_output_path), f"{project_name}_render_meta.json")
    try:
        with open(meta_json_path, "w", encoding="utf-8") as f:
            json.dump({
                "project_name": project_name,
                "resolution": f"{target_w}x{target_h}",
                "target_w": target_w,
                "target_h": target_h,
                "bitrate_kbps": bitrate_kbps,
                "rate_control": rate_control,
                "timeline_hash": tl_hash,
                "clip_count": total_clips,
            }, f, indent=2)
    except Exception as ex_m:
        print(f"Notice: could not save render meta: {ex_m}")

    # Mux combined video with clean VO audio (+faststart + real-time FFmpeg progress)
    mux_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", combined_video_path,
        "-i", vo_audio_path,
        "-c:v", "copy",
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        "-shortest",
        final_output_path
    ]
    ok, err = _run_ffmpeg_with_progress(
        mux_cmd,
        total_duration=max(1.0, float(total_timeline_duration)),
        label="Normalisasi Audio (-14 LUFS) & Muxing",
        progress_callback=progress_callback,
        pct_start=0.80,
        pct_end=0.98,
    )
    if not ok:
        mux_cmd_fallback = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", combined_video_path,
            "-i", vo_audio_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            "-shortest",
            final_output_path
        ]
        ok, err = _run_ffmpeg_with_progress(
            mux_cmd_fallback,
            total_duration=max(1.0, float(total_timeline_duration)),
            label="Muxing Audio VO (Fallback)",
            progress_callback=progress_callback,
            pct_start=0.80,
            pct_end=0.98,
        )
        if not ok:
            raise RuntimeError(f"Gagal multiplexing video dan audio VO: {err}")

    if progress_callback:
        progress_callback("Master video polos berhasil dibuat 100%!", 1.0)

    return os.path.abspath(final_output_path)


def render_cinematic_video(
    input_polos_path: str,
    output_cinematic_path: str,
    enable_letterbox: Union[bool, str] = False,
    enable_vignette: bool = False,
    enable_grain: bool = False,
    enable_hdr_clarity: bool = False,
    enable_halation: bool = False,
    enable_chromatic_aberration: bool = False,
    enable_anime_glow: bool = False,
    color_grade_preset: str = "Neutral Clean",
    particle_mode: str = "None",
    use_nvenc: bool = True,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    **kwargs
) -> bool:
    """
    Stage 2: Instantly burns cinematic retention overlays onto clean master video polos.
    Always reads the clean master video polos as input (clean reset, never stacked).
    Supports Realistic/Live-Action & 2D/Anime Suites:
    - 4K HDR Texture Clarity (Contrast Adaptive Sharpening)
    - 3D Anime Specular Bloom Glow (Planar RGB screen blend, zero purple shift)
    - 35mm Kodak Film Halation (warm highlight bleed)
    - Subtle Chromatic Aberration (optical glass dispersion)
    - Ultra-smooth seamless looping particles (Dust & Embers)
    - Real-time percentage & elapsed second progress updates
    Processes in 5-15 seconds with GPU NVENC.
    """
    if not os.path.exists(input_polos_path) or os.path.getsize(input_polos_path) == 0:
        raise ValueError(f"File video polos master tidak ditemukan: {input_polos_path}")

    out_dir = os.path.dirname(output_cinematic_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Check particle overlay mode
    has_particle = False
    particle_opacity = 0.40
    overlay_path = None

    if particle_mode == "Atmospheric Dust Motes":
        candidate = os.path.abspath("assets/overlays/dust_particles.mp4")
        if os.path.exists(candidate):
            overlay_path = candidate
            has_particle = True
            particle_opacity = 0.42
    elif particle_mode == "War / Battle Embers":
        candidate = os.path.abspath("assets/overlays/war_embers.mp4")
        if os.path.exists(candidate):
            overlay_path = candidate
            has_particle = True
            particle_opacity = 0.55

    # Auto-detect resolution and bitrate from master video polos
    target_w, target_h, inherited_br = get_video_stream_meta(input_polos_path)
    bitrate_kbps = kwargs.get("bitrate_kbps") or inherited_br or 10000

    filter_complex_str, out_map = build_cinematic_post_filter(
        enable_letterbox=enable_letterbox,
        enable_vignette=enable_vignette,
        enable_grain=enable_grain,
        enable_hdr_clarity=enable_hdr_clarity,
        enable_halation=enable_halation,
        enable_chromatic_aberration=enable_chromatic_aberration,
        enable_anime_glow=enable_anime_glow,
        color_grade_preset=color_grade_preset,
        has_particle_overlay=has_particle,
        particle_opacity=particle_opacity,
        target_w=target_w,
        target_h=target_h
    )

    # Subtitle burn-in support (Dynamic Word-by-Word ASS for Shorts)
    subtitle_ass_path = kwargs.get("subtitle_ass_path")
    if subtitle_ass_path and os.path.exists(subtitle_ass_path):
        rel_sub = os.path.relpath(subtitle_ass_path).replace("\\", "/")
        filter_complex_str += f";{out_map}subtitles=filename={rel_sub}[v_sub_out]"
        out_map = "[v_sub_out]"

    # Dynamic user-friendly action title
    if enable_anime_glow:
        action_label = f"Menerapkan Efek Visual 2D / Anime Bloom ({target_w}x{target_h} @ {bitrate_kbps}k CBR)"
    elif enable_halation or enable_hdr_clarity:
        action_label = f"Menerapkan Efek Sinematik Realistis ({target_w}x{target_h} @ {bitrate_kbps}k CBR)"
    else:
        action_label = f"Menerapkan Efek Sinematik ({target_w}x{target_h} @ {bitrate_kbps}k CBR)"

    # Probe total duration for fluid real-time progress bar
    total_dur = 1.0
    try:
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            input_polos_path
        ]
        res_probe = subprocess.run(probe_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5.0)
        total_dur = max(1.0, float(res_probe.stdout.strip()))
    except Exception:
        total_dur = 420.0

    if progress_callback:
        progress_callback(f"{action_label}: Menyiapkan encoder...", 0.05)

    inputs = ["-i", input_polos_path]
    if has_particle and overlay_path:
        inputs.extend(["-stream_loop", "-1", "-i", overlay_path])

    def _run_with_progress(enc: str, p_args: List[str], hw_args: Optional[List[str]] = None) -> tuple[bool, str]:
        cmd = [
            "ffmpeg", "-y",
            "-loglevel", "error",
            *(hw_args or []),
            *inputs,
            "-filter_complex", filter_complex_str,
            "-map", out_map,
            "-map", "0:a?",
            "-c:v", enc,
            *p_args,
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-movflags", "+faststart",
            "-shortest",
            "-progress", "pipe:1",
            output_cinematic_path
        ]
        stderr_chunks: List[str] = []
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1
            )

            def _drain_stderr():
                if proc.stderr:
                    for err_line in proc.stderr:
                        stderr_chunks.append(err_line)

            t_err = threading.Thread(target=_drain_stderr, daemon=True)
            t_err.start()

            assert proc.stdout is not None
            cur_speed = ""
            cur_fps = ""
            enc_tag = "GPU NVENC" if enc == "h264_nvenc" else "CPU libx264"
            for line in proc.stdout:
                line = line.strip()
                if line.startswith("speed="):
                    sv = line.split("=", 1)[1].strip()
                    if sv and sv != "N/A":
                        cur_speed = sv
                elif line.startswith("fps="):
                    fv = line.split("=", 1)[1].strip()
                    if fv and fv not in ("0", "0.0", "N/A"):
                        cur_fps = fv
                elif line.startswith("out_time_us="):
                    try:
                        us = int(line.split("=")[1])
                        if us < 0:
                            continue
                        curr_sec = us / 1_000_000.0
                        pct = min(0.98, max(0.05, 0.05 + 0.93 * (curr_sec / max(1.0, total_dur))))
                        if progress_callback:
                            tele = [enc_tag]
                            if cur_speed:
                                tele.append(cur_speed)
                            if cur_fps:
                                tele.append(f"{cur_fps} fps")
                            progress_callback(
                                f"{action_label}: {curr_sec:.1f}s / {total_dur:.1f}s ({pct*100:.0f}%) · {' · '.join(tele)}",
                                pct,
                            )
                    except Exception:
                        pass

            proc.wait()
            t_err.join(timeout=2.0)
            err_text = "".join(stderr_chunks).strip()
            ok_out = proc.returncode == 0 and os.path.exists(output_cinematic_path) and os.path.getsize(output_cinematic_path) > 0
            return ok_out, err_text
        except Exception as ex:
            return False, str(ex)

    last_err = ""
    # 1. Try NVENC first (CUDA hwaccel -> auto -> SW decode + GPU NVENC encode)
    if use_nvenc:
        nv_args = [
            "-preset", "p4",
            "-spatial-aq", "1",
            "-rc", "cbr",
            "-b:v", f"{bitrate_kbps}k",
            "-minrate", f"{bitrate_kbps}k",
            "-maxrate", f"{bitrate_kbps}k",
            "-bufsize", f"{bitrate_kbps*2}k"
        ]
        ok, last_err = _run_with_progress("h264_nvenc", nv_args, ["-hwaccel", "cuda"])
        if not ok:
            ok, last_err = _run_with_progress("h264_nvenc", nv_args, ["-hwaccel", "auto"])
        if not ok:
            ok, last_err = _run_with_progress("h264_nvenc", nv_args, [])
        if ok:
            if progress_callback:
                progress_callback("Video sinematik GPU NVENC berhasil dibuat 100%!", 1.0)
            return True
        print(f"NVENC cinematic overlay failed ({last_err[:200]}), falling back to CPU libx264...")

    # 2. CPU fallback
    cpu_args = [
        "-preset", "veryfast",
        "-b:v", f"{bitrate_kbps}k",
        "-minrate", f"{bitrate_kbps}k",
        "-maxrate", f"{bitrate_kbps}k",
        "-bufsize", f"{bitrate_kbps*2}k"
    ]
    ok, last_err = _run_with_progress("libx264", cpu_args)
    if ok:
        if progress_callback:
            progress_callback("Video sinematik berhasil dibuat 100%!", 1.0)
        return True
    raise RuntimeError(f"FFmpeg post-processing gagal: {last_err[:400] or 'Unknown FFmpeg error'}")


def render_cinematic_direct(
    project_name: str,
    clips: List[Dict[str, Any]],
    image_dir: str,
    vo_audio_path: str,
    output_cinematic_path: str,
    # Cinematic effect options (same as render_cinematic_video)
    enable_letterbox: Union[bool, str] = False,
    enable_vignette: bool = False,
    enable_grain: bool = False,
    enable_hdr_clarity: bool = False,
    enable_halation: bool = False,
    enable_chromatic_aberration: bool = False,
    enable_anime_glow: bool = False,
    color_grade_preset: str = "Neutral Clean",
    particle_mode: str = "None",
    use_nvenc: bool = True,
    batch_size: int = 15,
    target_resolution: str = "1920x1080",
    bitrate_kbps: int = 10000,
    rate_control: str = "cbr",
    progress_callback: Optional[Callable[[str, float], None]] = None,
    # Optional: reuse an existing polos video if already rendered
    existing_polos_path: Optional[str] = None,
    subtitle_ass_path: Optional[str] = None,
    timeline_hash: Optional[str] = None,
) -> bool:
    """
    Render Ken Burns + VO + cinematic effects in one shot — no intermediate _polos.mp4 required.

    Strategy:
    1. If existing_polos_path is provided and the file exists, skip the Ken Burns render phase
       and go straight to the cinematic effects pass (reusing the existing polos).
    2. Otherwise render a temporary polos video to a temp path, apply cinematic effects, then
       clean up the temp polos. The _polos.mp4 file in output/ is never created unless the caller
       explicitly passes output_polos as existing_polos_path.

    Progress is split: 0–70% Ken Burns render, 70–100% cinematic burn.
    If polos is reused, 0–5% preparation, 5–100% cinematic burn.
    """
    out_dir = os.path.dirname(output_cinematic_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    temp_polos_path = None
    polos_to_use = None
    cleanup_temp = False

    # ── Phase 1: Determine source video ───────────────────────────────────
    if existing_polos_path and os.path.exists(existing_polos_path) and os.path.getsize(existing_polos_path) > 0:
        polos_to_use = existing_polos_path
        if progress_callback:
            progress_callback(
                f"♻️ Video polos ditemukan — melewati render Ken Burns, langsung membakar efek sinematik...",
                0.05
            )
    else:
        # Render Ken Burns to a temporary path
        temp_dir = os.path.join("temp", project_name)
        os.makedirs(temp_dir, exist_ok=True)
        temp_polos_path = os.path.join(temp_dir, f"{project_name}_temp_polos_cinematic.mp4")
        cleanup_temp = True

        def _kb_progress(msg: str, pct: float) -> None:
            if progress_callback:
                # Map Ken Burns phase to 0–68%
                progress_callback(f"[Ken Burns] {msg}", pct * 0.68)

        ok_kb = render_project_video(
            project_name=project_name,
            clips=clips,
            image_dir=image_dir,
            vo_audio_path=vo_audio_path,
            output_path=temp_polos_path,
            batch_size=batch_size,
            use_nvenc=use_nvenc,
            progress_callback=_kb_progress,
            target_resolution=target_resolution,
            bitrate_kbps=bitrate_kbps,
            rate_control=rate_control,
            timeline_hash=timeline_hash,
        )

        if not ok_kb or not os.path.exists(temp_polos_path) or os.path.getsize(temp_polos_path) == 0:
            if progress_callback:
                progress_callback("❌ Gagal merender video Ken Burns sementara.", 0.68)
            return False

        polos_to_use = temp_polos_path
        if progress_callback:
            progress_callback("✓ Render Ken Burns selesai. Memulai efek sinematik...", 0.70)

    # ── Phase 2: Cinematic effects pass ───────────────────────────────────
    def _fx_progress(msg: str, pct: float) -> None:
        if progress_callback:
            if cleanup_temp:
                # Ken Burns took 0–70%, cinematic takes 70–100%
                mapped = 0.70 + pct * 0.30
            else:
                # Reusing polos: entire bar is cinematic
                mapped = 0.05 + pct * 0.95
            progress_callback(msg, mapped)

    ok_fx = render_cinematic_video(
        input_polos_path=polos_to_use,
        output_cinematic_path=output_cinematic_path,
        enable_letterbox=enable_letterbox,
        enable_vignette=enable_vignette,
        enable_grain=enable_grain,
        enable_hdr_clarity=enable_hdr_clarity,
        enable_halation=enable_halation,
        enable_chromatic_aberration=enable_chromatic_aberration,
        enable_anime_glow=enable_anime_glow,
        color_grade_preset=color_grade_preset,
        particle_mode=particle_mode,
        use_nvenc=use_nvenc,
        progress_callback=_fx_progress,
        bitrate_kbps=bitrate_kbps,
        subtitle_ass_path=subtitle_ass_path,
    )

    # ── Cleanup temp polos ─────────────────────────────────────────────────
    if cleanup_temp and temp_polos_path and os.path.exists(temp_polos_path):
        try:
            os.remove(temp_polos_path)
        except Exception:
            pass

    if ok_fx and progress_callback:
        progress_callback("🎉 Video sinematik langsung berhasil dibuat!", 1.0)

    return ok_fx
