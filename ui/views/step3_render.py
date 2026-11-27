"""
Langkah 3 · Render App / Import ke CapCut Desktop
Memberikan 2 jalur produksi jelas setelah Timeline selesai:
1. Render di App (Video Master Bersih · 8x GPU NVENC Klip + 4x GPU Chunk)
2. Import Langsung ke CapCut Desktop (Mode 1 Timeline Editable + 5 Variasi Ken Burns + Subtitle 1 Baris)
"""
import os
import json
import subprocess
from typing import Dict, Any

import streamlit as st

from engine.system_check import concat_bab_audio_files
from engine.renderer import render_project_video
from engine.srt_generator import generate_youtube_chapters
from engine.project_store import (
    load_timeline_clips,
    preflight_check_render,
    compute_timeline_hash,
)
from engine.capcut_exporter import (
    KEN_BURNS_MODES,
    detect_capcut_environment,
    export_timeline_to_capcut,
    list_capcut_style_templates,
    load_capcut_config,
    save_capcut_config,
)
from ui.components import open_folder_safe, pill_html, render_notice, render_step_pager, LiveProgressTracker


def _render_capcut_import_tab(ctx: Dict[str, Any], clips_r: list) -> None:
    project = ctx["project"]
    assets = ctx["assets"]

    cfg = load_capcut_config()
    env = detect_capcut_environment(cfg.get("draft_root"))

    # Defaults for CapCut import controls
    st.session_state.setdefault(f"cc_name_{project}", f"NarraCut_{project}")
    st.session_state.setdefault(
        f"cc_res_{project}",
        "1080x1920 (9:16 Vertikal — Shorts/Reels)" if ctx["is_vertical_project"] else "1920x1080 (16:9 Full HD)",
    )
    st.session_state.setdefault(f"cc_kb_on_{project}", True)
    st.session_state.setdefault(f"cc_kb_mode_{project}", list(KEN_BURNS_MODES.keys())[0])
    st.session_state.setdefault(f"cc_sub_mode_{project}", "Subtitle 1 Baris CapCut (3–7 Kata)")

    with st.container(border=True):
        # Status header
        if env["root_exists"] and env["compatible_json"]:
            st_pill = pill_html(f"CapCut Siap · {env['draft_count']} Proyek Lokal", "blue")
        elif env["root_exists"]:
            st_pill = pill_html("Folder Draft Ditemukan", "muted")
        else:
            st_pill = pill_html("Folder CapCut Belum Terdeteksi", "dark")

        st.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
            f'<span style="font-size:19px;font-weight:600;">Kirim Timeline Editable Langsung ke CapCut PC</span>'
            f'{st_pill}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Lokasi Draft Aktif: `{env['draft_root']}` · Semua gambar, audio VO, keyframe Ken Burns, dan subtitle 1 baris "
            f"otomatis masuk menjadi track native CapCut untuk di-edit & render final di CapCut."
        )

        if env["capcut_running"]:
            render_notice(
                "**CapCut.exe sedang terbuka!** Tutup aplikasi CapCut terlebih dahulu sebelum menekan tombol kirim "
                "agar daftar proyek (`root_meta_info.json`) tidak tertimpa saat CapCut ditutup.",
                highlight=True,
            )

        with st.expander("Atur Lokasi Folder Draft CapCut (Opsional)", expanded=not env["root_exists"]):
            new_root = st.text_input("Path Folder Draft CapCut", value=env["draft_root"], key=f"cc_root_in_{project}")
            if st.button("Simpan Lokasi Draft", key=f"cc_root_save_{project}"):
                save_capcut_config({"draft_root": new_root.strip()})
                st.toast("Lokasi draft CapCut disimpan.")
                st.rerun()

        st.divider()

        c1, c2 = st.columns([1.4, 1.2])
        with c1:
            cc_name = st.text_input("Nama Proyek di CapCut", key=f"cc_name_{project}")
        with c2:
            cc_res = st.selectbox(
                "Rasio Kanvas CapCut",
                [
                    "1920x1080 (16:9 Full HD)",
                    "1080x1920 (9:16 Vertikal — Shorts/Reels)",
                ],
                key=f"cc_res_{project}",
            )

        kb1, kb2 = st.columns([1.0, 1.8], vertical_alignment="center")
        with kb1:
            kb_on = st.checkbox("Aktifkan Animasi Ken Burns (Keyframe Native)", key=f"cc_kb_on_{project}")
        with kb2:
            kb_mode = st.selectbox(
                "Variasi Gerakan Ken Burns",
                list(KEN_BURNS_MODES.keys()),
                key=f"cc_kb_mode_{project}",
                disabled=not kb_on,
            )
        if kb_on:
            st.caption(f"Mode aktif: {KEN_BURNS_MODES[kb_mode]['desc']} (Otomatis anti-arah kembar & anti-tepi hitam).")

        s1, s2 = st.columns([1.2, 1.4])
        with s1:
            sub_choice = st.selectbox(
                "Subtitle Track di CapCut",
                [
                    "Subtitle 1 Baris CapCut (3–7 Kata)",
                    "Subtitle Kinetik Adaptif (1–2 Kata)",
                    "Tanpa Subtitle (Impor SRT Manual)",
                ],
                key=f"cc_sub_mode_{project}",
            )
        with s2:
            tpl_list = list_capcut_style_templates(env["draft_root"]) if env["root_exists"] else []
            tpl_labels = ["Default NarraCut (Putih + Outline Hitam Rapi)"] + [t["label"] for t in tpl_list]
            tpl_pick = st.selectbox(
                "Tiru Style Subtitle dari Proyek CapCut Anda",
                tpl_labels,
                key=f"cc_tpl_pick_{project}",
                disabled=("Tanpa Subtitle" in sub_choice),
            )
            tpl_draft = None
            if tpl_pick != tpl_labels[0]:
                tpl_draft = next((t["draft_name"] for t in tpl_list if t["label"] == tpl_pick), None)

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        can_export = env["root_exists"] and env["compatible_json"] and len(clips_r) > 0 and ctx["has_vo"]
        if st.button(
            "Buat Proyek di CapCut Desktop Sekarang",
            type="primary",
            disabled=not can_export,
            use_container_width=True,
            key=f"go_capcut_export_{project}",
        ):
            try:
                eff_vo = ctx["get_effective_vo"]()
                order = st.session_state.get(ctx["audio_order_key"], list(ctx["all_audio"]))
                cc_path = os.path.join("temp", f"{project}_vo_concat.wav")
                if len(order) > 1 and not (os.path.exists(cc_path) and os.path.getsize(cc_path) > 0):
                    bab_l = [{"path": os.path.join(ctx["audio_dir"], f), "bab_num": i + 1, "img_start": 0, "img_end": 9999, "filename": f} for i, f in enumerate(order)]
                    eff_vo = concat_bab_audio_files(bab_l, project, "temp")

                td = {}
                if os.path.exists(ctx["cache_transcript"]):
                    with open(ctx["cache_transcript"], "r", encoding="utf-8") as ft:
                        td = json.load(ft)

                res_wh = cc_res.split(" ")[0].split("x")
                cw, ch = int(res_wh[0]), int(res_wh[1])
                sub_arg = "none" if "Tanpa" in sub_choice else ("adaptive" if "Adaptif" in sub_choice else "capcut_1line")

                with st.spinner("Menyusun draft native CapCut Desktop (timeline + keyframe Ken Burns + subtitle 1 baris)..."):
                    receipt = export_timeline_to_capcut(
                        project_name=project,
                        clips=clips_r,
                        image_dir=assets["image_dir"],
                        vo_audio_path=eff_vo,
                        vo_duration_sec=ctx["vo_dur"],
                        draft_root=env["draft_root"],
                        capcut_project_name=cc_name,
                        canvas_width=cw,
                        canvas_height=ch,
                        enable_ken_burns=kb_on,
                        ken_burns_mode=kb_mode,
                        subtitle_mode=sub_arg,
                        style_template_draft=tpl_draft,
                        transcript_data=td,
                        srt_capcut_path=ctx["srt_capcut_id_path"],
                        srt_adaptive_path=ctx["srt_adaptive_path"],
                    )
                st.toast(f"Proyek CapCut '{receipt['capcut_draft_name']}' siap dibuka di CapCut!")
                st.rerun()
            except Exception as e:
                st.error(f"Gagal membuat proyek CapCut: {e}")

    # Show last export receipt if available
    receipt_path = os.path.join("temp", f"{project}_capcut_exported.json")
    if os.path.exists(receipt_path):
        try:
            with open(receipt_path, "r", encoding="utf-8") as fr:
                rec = json.load(fr)
            render_notice(
                f"**Proyek CapCut Tersedia:** `{rec.get('capcut_draft_name')}` · "
                f"{rec.get('photo_clips')} klip gambar ({rec.get('ken_burns_mode')}) · "
                f"{rec.get('subtitle_segments')} blok subtitle 1 baris · Kanvas `{rec.get('canvas')}`.",
                highlight=True,
            )
            ac1, ac2 = st.columns(2)
            with ac1:
                if st.button("Buka Folder Draft CapCut", key=f"cc_open_dir_{project}", use_container_width=True):
                    open_folder_safe(rec.get("draft_dir", env["draft_root"]))
            with ac2:
                if env.get("capcut_exe") and st.button("Luncurkan CapCut Desktop", type="primary", key=f"cc_launch_{project}", use_container_width=True):
                    try:
                        subprocess.Popen([env["capcut_exe"]])
                        st.toast("CapCut Desktop sedang dibuka...")
                    except Exception as ex:
                        st.error(f"Gagal membuka CapCut: {ex}")
        except Exception:
            pass


def render_step3_render(ctx: Dict[str, Any]) -> None:
    project = ctx["project"]
    assets = ctx["assets"]
    clips_r = st.session_state.get(ctx["clips_key"])
    if not clips_r:
        clips_r = load_timeline_clips(project)
        if clips_r:
            st.session_state[ctx["clips_key"]] = clips_r

    st.markdown(
        '<div class="a-tile-h2">Render Video atau Import ke CapCut.</div>'
        '<div class="a-tile-sub">Pilih jalur produksi akhir: render GPU langsung di NarraCut Studio, atau kirim timeline editable (Ken Burns + Subtitle 1 Baris) langsung ke CapCut Desktop.</div>',
        unsafe_allow_html=True,
    )

    if not clips_r or not ctx["has_vo"]:
        render_notice("Susun timeline terlebih dahulu di **2. Timeline** (atau gunakan Auto-Pilot di **1. Media**) sebelum melanjutkan.")
        render_step_pager(3)
        return

    tab_render, tab_capcut = st.tabs([
        "Render di App (FFmpeg GPU)",
        "Import ke CapCut Desktop (Mode 1 · Editable)",
    ])

    with tab_capcut:
        _render_capcut_import_tab(ctx, clips_r)

    with tab_render:
        _render_app_render_tab(ctx, clips_r)

    render_step_pager(3)


def _render_app_render_tab(ctx: Dict[str, Any], clips_r: list) -> None:
    project = ctx["project"]
    assets = ctx["assets"]

    # Clean single-mode defaults (no cinematic/optical/grading/preset clutter)
    st.session_state.setdefault(
        f"r_res_{project}",
        "1080x1920 (9:16 Vertikal — Shorts/Reels)" if ctx["is_vertical_project"] else "1920x1080 (16:9 Full HD)",
    )
    st.session_state.setdefault(f"r_br_{project}", "10000 Kbps CBR (Master Studio)")
    st.session_state.setdefault(f"nv_{project}", True)
    st.session_state.setdefault(f"bsz_{project}", 10)

    eff_vo = ctx["get_effective_vo"]()
    pf_ok, pf_errs, pf_warns = preflight_check_render(project, clips_r, assets["image_dir"], eff_vo)
    for err in pf_errs:
        render_notice(f"**Pre-Flight Gagal:** {err}", highlight=True)
    for w in pf_warns:
        render_notice(f"**Catatan:** {w}")

    # ── CLEAN MASTER GPU RENDER CONFIGURATOR CARD ───────────────────────────
    with st.container(border=True):
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
            f'<span style="font-size:19px;font-weight:600;">Render Video Master (Bersih · Tanpa Efek Sinematik)</span>'
            f'{pill_html("6x GPU Klip · 3x GPU Chunk", "blue") if ctx["hw"]["nvenc_ok"] else pill_html("CPU Fallback", "muted")}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Menghasilkan video master bersih (Ken Burns subpixel + transisi halus + audio VO -14 LUFS) "
            "dengan pemanfaatan penuh NVIDIA NVENC & CUDA Decode."
        )

        m1, m2 = st.columns(2)
        res_opts = [
            "1920x1080 (16:9 Full HD)",
            "1920x816 (2.35:1 CinemaScope)",
            "1920x960 (2:1 Cinema Widescreen)",
            "1080x1920 (9:16 Vertikal — Shorts/Reels)",
        ]
        with m1:
            res_choice = st.selectbox("Resolusi Output", res_opts, key=f"r_res_{project}")
        with m2:
            br_choice = st.selectbox(
                "Kualitas Bitrate",
                ["10000 Kbps CBR (Master Studio)", "6000 Kbps CBR (High Quality Web)"],
                key=f"r_br_{project}",
            )

        b_opt1, b_opt2, b_go = st.columns([1.45, 1.25, 1.7], vertical_alignment="center")
        with b_opt1:
            use_nvenc = st.checkbox(
                "Akselerasi GPU NVENC (Maksimal)",
                key=f"nv_{project}",
            )
        with b_opt2:
            batch_sz = st.slider(
                "Ukuran Chunk (Optimal: 10)",
                min_value=6,
                max_value=24,
                key=f"bsz_{project}",
                help="10 klip/chunk adalah setelan tercepat & aman VRAM untuk 16 thread CPU + RTX 2060 6GB (6x GPU klip · 3x GPU chunk paralel).",
            )
        with b_go:
            btn_render = st.button(
                "Render Video Sekarang",
                type="primary",
                disabled=not pf_ok,
                use_container_width=True,
                key=f"go_render_{project}",
            )

    # ── EXECUTE CLEAN MASTER RENDER ─────────────────────────────────────────
    if btn_render:
        order = st.session_state.get(ctx["audio_order_key"], list(ctx["all_audio"]))
        cc_path = os.path.join("temp", f"{project}_vo_concat.wav")
        if len(order) > 1 and not (os.path.exists(cc_path) and os.path.getsize(cc_path) > 0):
            bab_l = [{"path": os.path.join(ctx["audio_dir"], f), "bab_num": i + 1, "img_start": 0, "img_end": 9999, "filename": f} for i, f in enumerate(order)]
            eff_vo = concat_bab_audio_files(bab_l, project, "temp")

        r_stages = ["Render Klip (6x GPU)", "Batch Chunk (3x GPU)", "Gabung & Loudnorm", "Chapters"]
        tracker = LiveProgressTracker(f"Merender {project}", stages=r_stages)
        try:
            td = {}
            if os.path.exists(ctx["cache_transcript"]):
                with open(ctx["cache_transcript"], "r", encoding="utf-8") as ft:
                    td = json.load(ft)

            tl_hash = compute_timeline_hash(clips_r, eff_vo)

            def _polos_cb(m, p):
                st_i = 0 if p < 0.55 else (1 if p < 0.76 else 2)
                tracker.update(m, p * 0.96, stage=st_i)

            render_project_video(
                project_name=project,
                clips=clips_r,
                image_dir=assets["image_dir"],
                vo_audio_path=eff_vo,
                output_path=ctx["output_polos"],
                batch_size=batch_sz,
                use_nvenc=use_nvenc,
                progress_callback=_polos_cb,
                target_resolution=res_choice.split(" ")[0],
                bitrate_kbps=int(br_choice.split(" ")[0]),
                rate_control="cbr",
                timeline_hash=tl_hash,
            )

            tracker.set_stage(3, "Menyusun YouTube Chapters...", 0.97)
            generate_youtube_chapters(
                project, td, ctx["bab_boundaries"], clips_r, ctx["vo_dur"],
                os.path.join(ctx["output_proj_dir"], f"{project}_youtube_chapters.txt"),
            )
            tracker.update("Render selesai 100%!", 1.0, stage=3, force=True)
            st.toast("Video master berhasil dirender!")
            st.rerun()
        except Exception as e:
            tracker.fail(str(e))
            st.error(f"Gagal merender video: {e}")

    # ── CINEMA VIDEO PLAYER (#000000 TRUE VOID) ─────────────────────────────
    if ctx["has_polos"] or ctx["has_cinematic"]:
        st.markdown('<div class="a-sec-h3">Pratinjau Hasil Video</div>', unsafe_allow_html=True)
        vid_opts = []
        if ctx["has_polos"]:
            vid_opts.append(("Video Master Final", ctx["output_polos"]))
        if ctx["has_cinematic"]:
            vid_opts.append(("Video Sinematik (Arsip)", ctx["output_cinematic"]))

        if len(vid_opts) > 1:
            pick_lbl = st.radio("Pilih versi pratinjau", [v[0] for v in vid_opts], horizontal=True, label_visibility="collapsed")
            active_vid = next(v[1] for v in vid_opts if v[0] == pick_lbl)
        else:
            active_vid = vid_opts[0][1]

        st.markdown('<div class="a-cinema">', unsafe_allow_html=True)
        st.video(active_vid)
        st.markdown('</div>', unsafe_allow_html=True)

        v1, v2 = st.columns([1.4, 2.6], vertical_alignment="center")
        with v1:
            if st.button("Buka Folder Output", key="r_open_out", use_container_width=True):
                open_folder_safe(ctx["output_proj_dir"])
        with v2:
            sz_mb = os.path.getsize(active_vid) / (1024 * 1024)
            st.caption(f"File aktif: `{os.path.basename(active_vid)}` · {sz_mb:.1f} MB · Pembersihan cache tersedia global di halaman Library.")
