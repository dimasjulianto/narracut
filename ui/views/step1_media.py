"""
Langkah 1 · Media & Auto-Pilot
Side-by-side Gambar + Suara di kartu putih bersih, diikuti Dark Tile Auto-Pilot 1-Klik di bawahnya.
"""
import os
from typing import Dict, Any

import pandas as pd
import streamlit as st

from engine.system_check import (
    auto_number_project_images,
    natural_sort_key,
    save_audio_order,
    load_audio_order,
    concat_bab_audio_files,
)
from engine.transcriber import transcribe_audio, transcribe_multi_bab_audio
from engine.aligner import align_images_to_transcript
from engine.video_effects import assign_effects_to_clips
from engine.renderer import render_project_video
from engine.srt_generator import (
    generate_srt_capcut_id,
    generate_srt_youtube_id,
    generate_youtube_chapters,
)
from engine.project_store import (
    save_timeline_clips,
    preflight_check_render,
    compute_timeline_hash,
)
from ui.components import open_folder_safe, pill_html, render_step_pager, LiveProgressTracker
from ui.state import get_audio_duration_fast


def _clear_concat(path: str) -> None:
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass


def render_step1_media(ctx: Dict[str, Any]) -> None:
    project = ctx["project"]
    assets = ctx["assets"]
    num_images = ctx["num_images"]
    all_audio = ctx["all_audio"]
    audio_dir = ctx["audio_dir"]
    audio_order_key = ctx["audio_order_key"]
    concat_cache = os.path.join("temp", f"{project}_vo_concat.wav")

    st.markdown(
        '<div class="a-tile-h2">Siapkan Media Proyek.</div>'
        '<div class="a-tile-sub">Masukkan gambar visual di kolom kiri dan rekaman voiceover di kolom kanan. Setelah keduanya siap, Anda bisa langsung menjalankan Auto-Pilot 1-Klik atau lanjut mengedit timeline manual.</div>',
        unsafe_allow_html=True,
    )

    col_img, col_aud = st.columns(2)

    # ── LEFT CARD: GAMBAR VISUAL ────────────────────────────────────────────
    with col_img:
        with st.container(border=True):
            orient = "9:16 Vertikal" if ctx["is_vertical_project"] else "16:9 Widescreen"
            badge_img = pill_html(f"{num_images} Gambar · {orient}", "blue") if num_images > 0 else pill_html("Belum Ada Gambar", "muted")
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">'
                f'<span style="font-size:21px;font-weight:600;">Gambar Visual</span>{badge_img}</div>',
                unsafe_allow_html=True,
            )

            uploaded_imgs = st.file_uploader(
                "Drag & Drop Gambar (JPG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key=f"up_img_{project}",
            )
            if uploaded_imgs:
                for uf in uploaded_imgs:
                    with open(os.path.join(assets["image_dir"], uf.name), "wb") as fo:
                        fo.write(uf.getbuffer())
                st.toast(f"{len(uploaded_imgs)} gambar ditambahkan.")
                st.rerun()

            b1, b2 = st.columns(2)
            with b1:
                if st.button("Buka Folder Gambar", key="open_img_dir", use_container_width=True):
                    open_folder_safe(assets["image_dir"])
            with b2:
                if st.button("Muat Ulang Gambar", key="ref_img_dir", use_container_width=True):
                    st.rerun()

            need_num = any(not f[:3].isdigit() for f in assets["images"]) if assets["images"] else False
            if need_num and assets.get("has_script"):
                if st.button("Standarisasi Penomoran Otomatis (001...)", key="btn_autonum", use_container_width=True):
                    ok, msg = auto_number_project_images(project, "assets")
                    st.toast(msg) if ok else st.error(msg)
                    if ok:
                        st.rerun()

            if num_images > 0:
                with st.expander(f"Pratinjau Daftar Gambar ({num_images} file)"):
                    mode = st.radio("Tampilan", ["Galeri", "Tabel"], horizontal=True, key=f"vmode_{project}", label_visibility="collapsed")
                    if mode == "Galeri":
                        gcols = st.columns(3)
                        for idx, fn in enumerate(assets["images"][:18]):
                            fp = os.path.join(assets["image_dir"], fn)
                            with gcols[idx % 3]:
                                if os.path.exists(fp):
                                    st.image(fp, use_container_width=True)
                                st.caption(f"#{idx + 1} · {fn[:22]}")
                        if num_images > 18:
                            st.caption(f"Menampilkan 18 dari {num_images} gambar.")
                    else:
                        st.dataframe(
                            pd.DataFrame({"No": range(1, num_images + 1), "Nama File": assets["images"]}),
                            use_container_width=True,
                            height=240,
                            hide_index=True,
                        )

    # ── RIGHT CARD: AUDIO VOICEOVER ─────────────────────────────────────────
    with col_aud:
        with st.container(border=True):
            badge_aud = pill_html(f"{len(all_audio)} Track · {ctx['dur_str']}", "blue") if all_audio else pill_html("Belum Ada Suara", "muted")
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">'
                f'<span style="font-size:21px;font-weight:600;">Audio Voiceover</span>{badge_aud}</div>',
                unsafe_allow_html=True,
            )

            default_order = sorted(list(all_audio), key=natural_sort_key)
            saved_order = load_audio_order(project, "temp")
            if audio_order_key not in st.session_state:
                st.session_state[audio_order_key] = (
                    saved_order if (saved_order and set(saved_order) == set(all_audio)) else list(default_order)
                )
            cur_order = st.session_state[audio_order_key]
            if set(cur_order) != set(all_audio):
                new_f = sorted([f for f in all_audio if f not in cur_order], key=natural_sort_key)
                cur_order = [f for f in cur_order if f in all_audio] + new_f
                st.session_state[audio_order_key] = cur_order

            up_audios = st.file_uploader(
                "Drag & Drop Suara (WAV, MP3, M4A, FLAC)",
                type=["wav", "mp3", "m4a", "aac", "flac", "ogg"],
                accept_multiple_files=True,
                key=f"up_aud_{project}",
            )
            if up_audios:
                saved_names = []
                for upf in sorted(up_audios, key=lambda x: natural_sort_key(x.name)):
                    with open(os.path.join(audio_dir, upf.name), "wb") as fo:
                        fo.write(upf.getbuffer())
                    saved_names.append(upf.name)
                _clear_concat(concat_cache)
                combined = sorted(list(set(cur_order + saved_names)), key=natural_sort_key)
                st.session_state[audio_order_key] = combined
                save_audio_order(project, combined, "temp")
                st.toast(f"{len(saved_names)} file suara ditambahkan.")
                st.rerun()

            a1, a2 = st.columns(2)
            with a1:
                if st.button("Buka Folder Audio", key="open_aud_dir", use_container_width=True):
                    open_folder_safe(audio_dir)
            with a2:
                if st.button("Muat Ulang Audio", key="ref_aud_dir", use_container_width=True):
                    st.rerun()

            if cur_order:
                for idx, fname in enumerate(cur_order):
                    fp2 = os.path.join(audio_dir, fname)
                    fd = get_audio_duration_fast(fp2)
                    fds = f"{int(fd // 60)}m {int(fd % 60):02d}s" if fd > 0 else "—"
                    st.markdown(f"**#{idx + 1}** · `{fname}` *({fds})*")
                    if os.path.exists(fp2):
                        st.audio(fp2)
                    if len(cur_order) > 1:
                        u_col, d_col = st.columns(2)
                        with u_col:
                            if idx > 0 and st.button("Naik ▲", key=f"au_up_{idx}", use_container_width=True):
                                cur_order[idx], cur_order[idx - 1] = cur_order[idx - 1], cur_order[idx]
                                st.session_state[audio_order_key] = cur_order
                                save_audio_order(project, cur_order, "temp")
                                _clear_concat(concat_cache)
                                st.rerun()
                        with d_col:
                            if idx < len(cur_order) - 1 and st.button("Turun ▼", key=f"au_dn_{idx}", use_container_width=True):
                                cur_order[idx], cur_order[idx + 1] = cur_order[idx + 1], cur_order[idx]
                                st.session_state[audio_order_key] = cur_order
                                save_audio_order(project, cur_order, "temp")
                                _clear_concat(concat_cache)
                                st.rerun()

                if len(cur_order) > 1:
                    if st.button("Gabungkan Semua Track Audio", key="btn_merge_aud", use_container_width=True):
                        bab_like = [{"path": os.path.join(audio_dir, f), "bab_num": i + 1, "img_start": 0, "img_end": 9999, "filename": f} for i, f in enumerate(cur_order)]
                        concat_bab_audio_files(bab_like, project, "temp")
                        st.toast("Track audio digabungkan.")
                        st.rerun()

    # ── APPLE DARK TILE (#272729): 1-CLICK AUTO-PILOT ───────────────────────
    can_autopilot = num_images > 0 and ctx["has_vo"]
    st.markdown(
        '<div class="a-dark-tile">'
        '<div class="a-dark-eyebrow">JALUR CEPAT · AUTO-PILOT</div>'
        '<div class="a-dark-title">Satu Klik Langsung Jadi Video & Subtitle.</div>'
        '<p class="a-dark-sub">Lewati pengaturan manual. NarraCut akan menjalankan Whisper GPU, menyinkronkan gambar, merender video master bersih dengan akselerasi penuh GPU NVENC, dan menyiapkan file SRT secara otomatis.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        res_opts_ap = [
            "1920x1080 (16:9 Full HD)",
            "1080x1920 (9:16 Vertikal — Shorts/Reels)",
        ]
        def_res_idx = 1 if ctx["is_vertical_project"] else 0
        ap1, ap2, ap3 = st.columns([2.0, 1.3, 1.3], vertical_alignment="bottom")
        with ap1:
            ap_res = st.selectbox("Resolusi Output", res_opts_ap, index=def_res_idx, key=f"ap_res_{project}")
        with ap2:
            ap_lang = st.selectbox(
                "Bahasa Suara",
                ["id", "en"],
                format_func=lambda k: "Indonesia (--language id)" if k == "id" else "English / Auto",
                index=0,
                key=f"ap_lg_{project}",
            )
        with ap3:
            run_ap = st.button(
                "Mulai Produksi Otomatis",
                type="primary",
                disabled=not can_autopilot,
                use_container_width=True,
                key=f"run_ap_{project}",
            )

        ap_gate = st.checkbox(
            "Quality Gate: berhenti di Timeline jika >15% klip skor <65% (cegah render jika audio/gambar salah proyek)",
            value=True,
            key=f"ap_gate_{project}",
        )

        if not can_autopilot:
            st.caption("Tambahkan minimal 1 gambar dan 1 file suara di atas untuk mengaktifkan Auto-Pilot.")

        if run_ap and can_autopilot:
            ap_stages = ["Audio", "Whisper GPU", "Sinkronisasi", "Render GPU", "SRT & Chapters"]
            tracker = LiveProgressTracker(f"Auto-Pilot · {project}", stages=ap_stages)
            try:
                # ── Stage 0: Audio Preparation ──────────────────────────────
                tracker.set_stage(0, "Memeriksa & menyiapkan track audio voiceover...", 0.02)
                order = st.session_state.get(audio_order_key, list(all_audio))
                is_mb = bool(ctx["is_multi_bab"] and ctx["vo_bab_files"])

                # ── Stage 1: Whisper GPU Real-Time Transcription ────────────
                tracker.set_stage(1, "Memulai transkripsi Whisper GPU (progres realtime per segmen)...", 0.05)

                def _tr_cb(m, p):
                    tracker.update(f"[Whisper] {m}", 0.05 + p * 0.23, stage=1)

                if is_mb:
                    t_data = transcribe_multi_bab_audio(
                        ctx["vo_bab_files"], project, "large-v3-turbo", ap_lang, False, _tr_cb
                    )
                    if not (os.path.exists(concat_cache) and os.path.getsize(concat_cache) > 0):
                        tracker.update("Menggabungkan audio multi-BAB untuk render...", 0.28, stage=1, force=True)
                        concat_bab_audio_files(ctx["vo_bab_files"], project, "temp")
                    eff_vo = concat_cache if os.path.exists(concat_cache) else ctx["get_effective_vo"]()
                else:
                    if len(order) > 1 and not (os.path.exists(concat_cache) and os.path.getsize(concat_cache) > 0):
                        tracker.update(f"Menggabungkan {len(order)} track audio...", 0.04, stage=0, force=True)
                        bab_l = [
                            {"path": os.path.join(audio_dir, f), "bab_num": i + 1, "img_start": 0, "img_end": 9999, "filename": f}
                            for i, f in enumerate(order)
                        ]
                        concat_bab_audio_files(bab_l, project, "temp")
                    eff_vo = concat_cache if (len(order) > 1 and os.path.exists(concat_cache)) else ctx["get_effective_vo"]()
                    t_data = transcribe_audio(
                        eff_vo, project, "large-v3-turbo", ap_lang, False, _tr_cb, bab_boundaries=ctx["bab_boundaries"]
                    )

                eff_dur = float(t_data.get("duration") or get_audio_duration_fast(eff_vo) or ctx["vo_dur"])

                # ── Stage 2: Smart Alignment v2 (Prefix-Aware + Global DP) ──
                tracker.set_stage(2, f"Menyinkronkan {len(assets['images'])} gambar dengan Smart Aligner v2...", 0.29)
                res_parts = ap_res.split(" ")[0].split("x")
                tw, th = int(res_parts[0]), int(res_parts[1])
                is_vert = th > tw

                def _al_cb(m, p):
                    tracker.update(f"[Aligner] {m}", 0.29 + p * 0.07, stage=2)

                aligned = align_images_to_transcript(
                    assets["images"],
                    t_data.get("words", []),
                    eff_dur,
                    t_data.get("bab_boundaries") or ctx["bab_boundaries"],
                    progress_callback=_al_cb,
                )
                aligned = assign_effects_to_clips(aligned, is_vertical=is_vert)
                st.session_state[ctx["clips_key"]] = aligned
                save_timeline_clips(project, aligned)

                matched_n = sum(1 for c in aligned if c.get("match_status") == "matched")
                low_n = sum(1 for c in aligned if float(c.get("match_score", 0.0)) < 65.0)
                avg_m = (
                    sum(c.get("match_score", 0.0) for c in aligned if c.get("match_status") == "matched") / max(1, matched_n)
                    if matched_n else 0.0
                )
                tracker.update(
                    f"Sinkronisasi selesai: {matched_n}/{len(aligned)} klip terkunci (rata-rata {avg_m:.1f}%)",
                    0.36,
                    stage=2,
                    force=True,
                )

                # Quality Gate check before burning GPU render time
                if ap_gate and aligned and (low_n / len(aligned)) > 0.15:
                    tracker.fail(
                        f"Quality Gate aktif: {low_n}/{len(aligned)} klip skor < 65%. "
                        "Membuka langkah 2 (Timeline) agar Anda bisa meninjau sebelum render."
                    )
                    st.warning(
                        f"Auto-Pilot berhenti otomatis sebelum render karena **{low_n}/{len(aligned)} klip** "
                        f"memiliki skor `< 65%`. Periksa kesesuaian audio & gambar di **2. Timeline**."
                    )
                    st.session_state["studio_step"] = 2
                    st.rerun()

                ok_pf, pf_errs, _ = preflight_check_render(project, aligned, assets["image_dir"], eff_vo)
                if not ok_pf:
                    tracker.fail("; ".join(pf_errs))
                    for err in pf_errs:
                        st.error(err)
                else:
                    tl_hash = compute_timeline_hash(aligned, eff_vo)

                    # ── Stage 3: Clean GPU NVENC Master Render ──────────────
                    tracker.set_stage(3, "Merender video master bersih (6x GPU NVENC + Audio -14 LUFS)...", 0.37)

                    def _rn_cb(m, p):
                        tracker.update(m, 0.37 + p * 0.56, stage=3)

                    out_vid = render_project_video(
                        project_name=project,
                        clips=aligned,
                        image_dir=assets["image_dir"],
                        vo_audio_path=eff_vo,
                        output_path=ctx["output_polos"],
                        batch_size=10,
                        use_nvenc=True,
                        progress_callback=_rn_cb,
                        target_resolution=ap_res.split(" ")[0],
                        bitrate_kbps=10000,
                        rate_control="cbr",
                        timeline_hash=tl_hash,
                    )

                    # ── Stage 4: SRT & YouTube Chapters ─────────────────────
                    tracker.set_stage(4, "Menyiapkan file SRT CapCut, YouTube & Chapters...", 0.95)
                    generate_srt_capcut_id(t_data, ctx["srt_capcut_id_path"])
                    syt = generate_srt_youtube_id(t_data, ctx["srt_youtube_id_path"])
                    with open(ctx["srt_id_path"], "w", encoding="utf-8") as fl:
                        fl.write(syt)
                    generate_youtube_chapters(
                        project, t_data, t_data.get("bab_boundaries") or ctx["bab_boundaries"], aligned, eff_dur,
                        os.path.join(ctx["output_proj_dir"], f"{project}_youtube_chapters.txt"),
                    )
                    if out_vid and os.path.exists(out_vid):
                        tracker.update("Selesai 100%! Membuka hasil video...", 1.0, stage=4, force=True)
                        st.session_state["studio_step"] = 3
                        st.toast(f"Produksi Auto-Pilot selesai! ({matched_n}/{len(aligned)} klip sinkron {avg_m:.1f}%)")
                        st.rerun()
                    else:
                        tracker.fail("Render gagal menyelesaikan video.")
                        st.error("Render gagal menyelesaikan video.")
            except Exception as ex:
                tracker.fail(str(ex))
                st.error(f"Auto-Pilot terhenti: {ex}")

    render_step_pager(1)
