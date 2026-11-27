"""NarraCut Studio — Apple Global Nav, Frosted Sub-Nav, Live Progress & Shared Controls."""
import os
import re
import sys
import html
import json
import time
import subprocess
from typing import Dict, Any, Optional, List

import streamlit as st

from engine.transcriber import TRANSCRIBE_VOICE_SCRIPT, CUDA12_RUNTIME_DIR, FFMPEG_RUNTIME_DIR
from engine.srt_generator import generate_youtube_chapters
from ui.state import STUDIO_STEPS, format_gpu_short


def open_folder_safe(path: str, toast_msg: str = "Folder dibuka di Explorer.") -> None:
    """Open a directory in the OS file manager (Windows, macOS, Linux) with safe fallback."""
    abs_path = os.path.abspath(path)
    try:
        if os.name == "nt":
            os.startfile(abs_path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", abs_path])
        else:
            subprocess.Popen(["xdg-open", abs_path])
        st.toast(toast_msg)
    except Exception:
        st.info(f"Lokasi: `{abs_path}`")


def pill_html(label: str, variant: str = "muted") -> str:
    cls = {"blue": "a-pill-blue", "dark": "a-pill-dark", "muted": "a-pill-muted"}.get(variant, "a-pill-muted")
    return f'<span class="a-pill {cls}">{label}</span>'


def render_notice(message: str, highlight: bool = False) -> None:
    cls = "a-notice a-notice-blue" if highlight else "a-notice"
    formatted = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", message)
    st.markdown(f'<div class="{cls}">{formatted}</div>', unsafe_allow_html=True)


def render_global_nav(hw: Dict[str, Any]) -> None:
    """Persistent slim #000000 Apple Global Bar at the very top of every screen."""
    gpu_lbl = format_gpu_short(hw["cuda_meta"].get("gpu_name", "CPU"))
    cuda_dot = "#2997ff" if hw["cuda_ok"] else "#cccccc"
    nv_txt = "NVENC Ready" if hw["nvenc_ok"] else "CPU Encoder"
    wt_txt = "Whisper GPU Turbo" if hw["whisper_tool_ok"] else "Faster-Whisper"

    st.markdown(
        f'<div class="a-global-nav"><div class="a-global-inner">'
        f'<div class="a-global-brand">NarraCut Studio</div>'
        f'<div class="a-global-meta">'
        f'<span><span class="a-dot" style="background:{cuda_dot};"></span>{gpu_lbl}</span>'
        f'<span>{wt_txt}</span>'
        f'<span>{nv_txt}</span>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )


@st.dialog("Status Hardware & Runtime GPU")
def show_hardware_dialog(hw: Dict[str, Any]) -> None:
    gpu_name = hw["cuda_meta"].get("gpu_name", "Tidak terdeteksi")
    st.markdown(f"**GPU:** {gpu_name} (`{hw['cuda_meta'].get('compute_type', 'int8')}`)")
    st.markdown(f"**Video Encoder:** {'NVIDIA NVENC (6x Klip · 3x Chunk Parallel)' if hw['nvenc_ok'] else 'CPU libx264'}")
    st.markdown(f"**Whisper Script:** `{TRANSCRIBE_VOICE_SCRIPT}` ({'Tersedia' if hw['whisper_tool_ok'] else 'Fallback Internal'})")
    st.markdown(f"**CUDA 12 Runtime:** `{CUDA12_RUNTIME_DIR}`")
    st.markdown(f"**FFmpeg Runtime:** `{FFMPEG_RUNTIME_DIR}`")
    if st.button("Deteksi Ulang Hardware", type="primary", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()


def render_studio_header_and_steps(ctx: Dict[str, Any]) -> None:
    """
    Apple Frosted Sub-Nav + 4-Step Linear Configurator Bar.
    Replaces both the old sidebar AND the confusing Overview screen.
    """
    orient = "9:16 Vertikal" if ctx["is_vertical_project"] else "16:9 Widescreen"
    vid_status = "Video Sinematik Siap" if ctx["has_cinematic"] else ("Video Polos Siap" if ctx["has_polos"] else "Belum Dirender")

    st.markdown(
        f'<div class="a-subnav"><div class="a-subnav-inner">'
        f'<div><div class="a-subnav-title">{ctx["project"]}</div>'
        f'<div class="a-subnav-meta">{ctx["num_images"]} gambar · {ctx["dur_str"]} suara · {orient} · {vid_status}</div></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # Top utility row + 4-Step Pill Selector
    top_l, s1, s2, s3, s4, top_r = st.columns([1.05, 1.25, 1.25, 1.25, 1.25, 1.05])
    cur_step = st.session_state.get("studio_step", 1)
    done = ctx["step_done"]

    with top_l:
        if st.button("← Library", key="nav_back_lib", use_container_width=True):
            st.session_state["selected_project"] = None
            st.session_state["studio_step"] = 1
            st.rerun()

    for col, (sn, sname, _) in zip((s1, s2, s3, s4), STUDIO_STEPS):
        with col:
            check = "✓ " if done.get(sn) and cur_step != sn else f"{sn}. "
            if st.button(
                f"{check}{sname}",
                key=f"studio_nav_{sn}",
                type="primary" if cur_step == sn else "secondary",
                use_container_width=True,
            ):
                st.session_state["studio_step"] = sn
                st.rerun()

    with top_r:
        if st.button("Folder Output", key="nav_open_out", use_container_width=True):
            open_folder_safe(ctx["output_proj_dir"])

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)


def render_step_pager(current_step: int) -> None:
    """Clean bottom Next / Back pill buttons."""
    st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
    c_prev, _, c_next = st.columns([1.2, 2.6, 1.2])
    with c_prev:
        if current_step > 1:
            prev_lbl = STUDIO_STEPS[current_step - 2][1]
            if st.button(f"← {current_step - 1}. {prev_lbl}", key=f"pg_prev_{current_step}", use_container_width=True):
                st.session_state["studio_step"] = current_step - 1
                st.rerun()
    with c_next:
        if current_step < 4:
            next_lbl = STUDIO_STEPS[current_step][1]
            if st.button(f"Lanjut ke {current_step + 1}. {next_lbl} →", key=f"pg_next_{current_step}", type="primary", use_container_width=True):
                st.session_state["studio_step"] = current_step + 1
                st.rerun()


class LiveProgressTracker:
    """
    Apple Dark-Tile Real-Time Progress Indicator v2:
    - Stage Stepper (shows completed/active/pending stages clearly)
    - Monotonic guard (percentage never jumps backward on internal encoder fallbacks)
    - Stage-aware velocity ETA (smooth EMA based on active stage speed, not skewed by cached stages)
    - Smart DOM throttling (~150ms) to keep Streamlit responsive during fast FFmpeg telemetry
    - Safe HTML escaping + 3-line live activity feed + persistent error state (fail())
    """

    def __init__(
        self,
        title: str,
        stages: Optional[List[str]] = None,
        min_render_interval: float = 0.15,
    ):
        self.title = title
        self.stages = list(stages) if stages else []
        self.active_stage = 0
        self.start_ts = time.monotonic()
        self._stage_start_ts = self.start_ts
        self._stage_start_pct = 0.0
        self._last_pct = 0.0
        self._last_msg = "Menyiapkan proses..."
        self._last_render_ts = 0.0
        self._ema_rate: Optional[float] = None  # pct per second
        self._prev_sample_ts = self.start_ts
        self._prev_sample_pct = 0.0
        self._min_render_interval = max(0.0, float(min_render_interval))
        self._history: List[str] = []
        self._failed = False
        self._ph = st.empty()
        self.update("Menyiapkan proses...", 0.01, force=True)

    @staticmethod
    def _fmt(sec: float) -> str:
        s = max(0, int(round(sec)))
        m, r = divmod(s, 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h:02d}:{m:02d}:{r:02d}"
        return f"{m:02d}:{r:02d}"

    def set_stage(self, stage_idx: int, msg: Optional[str] = None, pct: Optional[float] = None) -> None:
        """Advance active stage cleanly and reset per-stage velocity baseline."""
        if self.stages:
            clamped = max(0, min(len(self.stages) - 1, int(stage_idx)))
            if clamped != self.active_stage:
                self.active_stage = clamped
                now = time.monotonic()
                self._stage_start_ts = now
                self._stage_start_pct = self._last_pct
                self._ema_rate = None
                self._prev_sample_ts = now
                self._prev_sample_pct = self._last_pct
        if msg is not None and pct is not None:
            self.update(msg, pct, force=True)
        elif msg is not None:
            self.update(msg, self._last_pct, force=True)

    def _compute_eta(self, now: float, p: float) -> str:
        if p >= 0.995:
            return "Selesai"
        dp_step = p - self._prev_sample_pct
        dt_step = now - self._prev_sample_ts
        if dp_step > 0.002 and dt_step >= 0.25:
            inst_rate = dp_step / dt_step
            self._ema_rate = inst_rate if self._ema_rate is None else (0.35 * inst_rate + 0.65 * self._ema_rate)
            self._prev_sample_ts = now
            self._prev_sample_pct = p

        # Prefer active-stage rate; blend with overall stage progress
        stage_el = now - self._stage_start_ts
        stage_dp = p - self._stage_start_pct
        rate = self._ema_rate
        if rate is None and stage_el > 1.2 and stage_dp > 0.01:
            rate = stage_dp / stage_el
        elif rate is None:
            total_el = now - self.start_ts
            if total_el > 1.5 and p > 0.03:
                rate = p / total_el

        if rate and rate > 1e-5:
            rem_sec = (1.0 - p) / rate
            # Clamp absurdly wild initial spikes (> 6 hours)
            if rem_sec <= 21600:
                return f"Sisa ~{self._fmt(rem_sec)}"
        return "Menghitung waktu..."

    def _render(self, msg: str, p: float, now: float, failed: bool = False) -> None:
        elapsed = now - self.start_ts
        eta_str = "Terhenti" if failed else self._compute_eta(now, p)
        pct_int = int(round(p * 100))

        safe_title = html.escape(str(self.title))
        safe_msg = html.escape(str(msg))

        dot_color = "#ff453a" if failed else ("#30d158" if p >= 0.995 else "#2997ff")
        pulse = "" if (failed or p >= 0.995) else "a-pulse"
        box_cls = "a-prog a-prog-err" if failed else "a-prog"
        fill_cls = "a-prog-fill a-prog-fill-err" if failed else ("a-prog-fill a-prog-fill-ok" if p >= 0.995 else "a-prog-fill")

        steps_html = ""
        if self.stages:
            pills = []
            for idx, st_lbl in enumerate(self.stages):
                s_esc = html.escape(st_lbl)
                if failed and idx == self.active_stage:
                    pills.append(f'<span class="a-prog-step a-prog-step-err">✕ {idx + 1}. {s_esc}</span>')
                elif p >= 0.995 or idx < self.active_stage:
                    pills.append(f'<span class="a-prog-step a-prog-step-done">✓ {idx + 1}. {s_esc}</span>')
                elif idx == self.active_stage:
                    pills.append(f'<span class="a-prog-step a-prog-step-act">● {idx + 1}. {s_esc}</span>')
                else:
                    pills.append(f'<span class="a-prog-step">○ {idx + 1}. {s_esc}</span>')
            steps_html = f'<div class="a-prog-steps">{"".join(pills)}</div>'

        hist_html = ""
        if len(self._history) > 1:
            recent = self._history[-4:-1]
            if recent:
                lines = "<br/>".join(f"• {html.escape(h)}" for h in recent)
                hist_html = f'<div class="a-prog-hist">{lines}</div>'

        self._ph.markdown(
            f'<div class="{box_cls}">'
            f'<div class="a-prog-top">'
            f'<span style="font-weight:600;"><span class="a-dot {pulse}" style="background:{dot_color};"></span>{safe_title}</span>'
            f'<span style="color:#cccccc;">{pct_int}% · {self._fmt(elapsed)} · {eta_str}</span>'
            f'</div>'
            f'{steps_html}'
            f'<div class="a-prog-bar"><div class="{fill_cls}" style="width:{pct_int}%;"></div></div>'
            f'<div class="a-prog-log">{safe_msg}</div>'
            f'{hist_html}'
            f'</div>',
            unsafe_allow_html=True,
        )
        self._last_render_ts = now

    def update(
        self,
        msg: str,
        pct: float,
        *,
        stage: Optional[int] = None,
        force: bool = False,
        allow_backtrack: bool = False,
    ) -> None:
        now = time.monotonic()
        if stage is not None and self.stages:
            clamped = max(0, min(len(self.stages) - 1, int(stage)))
            if clamped != self.active_stage:
                self.active_stage = clamped
                self._stage_start_ts = now
                self._stage_start_pct = self._last_pct
                self._ema_rate = None
                self._prev_sample_ts = now
                self._prev_sample_pct = self._last_pct
                force = True

        raw_p = max(0.0, min(1.0, float(pct)))
        p = raw_p if allow_backtrack else max(self._last_pct, raw_p)
        self._last_pct = p
        self._last_msg = msg

        # Keep concise milestone history (avoid duplicate noisy frame lines)
        clean_m = str(msg).strip()
        if clean_m and (not self._history or self._history[-1].split(":")[0] != clean_m.split(":")[0]):
            self._history.append(f"[{self._fmt(now - self.start_ts)}] {clean_m}")
            if len(self._history) > 12:
                self._history = self._history[-12:]

        should_render = (
            force
            or p >= 0.995
            or (now - self._last_render_ts) >= self._min_render_interval
        )
        if should_render:
            self._render(clean_m, p, now, failed=False)

    def fail(self, error_msg: str) -> None:
        """Keep progress card visible in red error state so user sees the exact failing stage."""
        self._failed = True
        now = time.monotonic()
        self._render(f"Gagal: {error_msg}", self._last_pct, now, failed=True)

    def clear(self) -> None:
        self._ph.empty()


def render_youtube_chapters_panel(ctx: Dict[str, Any], key_suffix: str) -> None:
    from engine.project_store import load_timeline_clips

    project = ctx["project"]
    output_proj_dir = ctx["output_proj_dir"]
    yt_path = os.path.join(output_proj_dir, f"{project}_youtube_chapters.txt")
    td = {}
    if os.path.exists(ctx["cache_transcript"]):
        try:
            with open(ctx["cache_transcript"], "r", encoding="utf-8") as fch:
                td = json.load(fch)
        except Exception:
            pass

    clips_cur = st.session_state.get(ctx["clips_key"]) or load_timeline_clips(project)
    txt_widget_key = f"txt_yt_{key_suffix}_{project}"

    if os.path.exists(yt_path):
        with open(yt_path, "r", encoding="utf-8") as fr:
            yt_text = fr.read()
    else:
        yt_text = generate_youtube_chapters(
            project, td, ctx["bab_boundaries"], clips_cur, ctx["vo_dur"], yt_path
        )

    st.caption(
        "Format resmi YouTube Chapters dimulai dari `00:00` (Title Case, deteksi pergantian topik lokal). "
        "Salin langsung ke deskripsi video YouTube."
    )
    yt_edited = st.text_area(
        "Segmen YouTube", value=yt_text, height=260, key=txt_widget_key, label_visibility="collapsed"
    )
    c1, c2, c3 = st.columns([1.2, 1.1, 1.1])
    with c1:
        if st.button("Buat Ulang Otomatis (Pintar)", key=f"btn_regen_yt_{key_suffix}_{project}", use_container_width=True):
            fresh = generate_youtube_chapters(
                project, td, ctx["bab_boundaries"], clips_cur, ctx["vo_dur"], yt_path
            )
            st.session_state[txt_widget_key] = fresh
            st.toast("YouTube Chapters berhasil disusun ulang sesuai konteks narasi!")
            st.rerun()
    with c2:
        if st.button("Simpan Perubahan .TXT", key=f"btn_save_yt_{key_suffix}_{project}", use_container_width=True):
            with open(yt_path, "w", encoding="utf-8") as fw:
                fw.write(yt_edited)
            st.toast("Segmen YouTube disimpan.")
    with c3:
        st.download_button(
            "Unduh .TXT",
            data=yt_edited,
            file_name=f"{project}_youtube_chapters.txt",
            mime="text/plain",
            key=f"btn_dl_yt_{key_suffix}_{project}",
            type="primary",
            use_container_width=True,
        )
