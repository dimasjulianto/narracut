"""Langkah 4 · Ekspor (SRT YouTube/CapCut/Adaptive, Panduan CapCut Offline, YouTube Chapters)."""
import os
import json
from typing import Dict, Any

import pandas as pd
import streamlit as st

from engine.system_check import (
    save_capcut_guide,
    load_capcut_guide,
    auto_generate_capcut_guide,
    export_capcut_guide_markdown,
)
from engine.srt_generator import generate_srt_capcut_id, generate_srt_youtube_id
from engine.project_store import load_timeline_clips
from ui.components import open_folder_safe, pill_html, render_notice, render_step_pager, render_youtube_chapters_panel


def render_step4_export(ctx: Dict[str, Any]) -> None:
    project = ctx["project"]
    cache_transcript = ctx["cache_transcript"]
    has_tr = os.path.exists(cache_transcript)

    st.markdown(
        '<div class="a-tile-h2">Ekspor & Publikasi.</div>'
        '<div class="a-tile-sub">Unduh subtitle SRT siap pakai untuk YouTube dan CapCut, panduan editing offline, serta segmen waktu YouTube.</div>',
        unsafe_allow_html=True,
    )

    if not has_tr:
        render_notice("Transkripsi belum tersedia. Jalankan **2. Timeline** (atau Auto-Pilot di **1. Media**) terlebih dahulu.")
        render_step_pager(4)
        return

    b1, b2 = st.columns([1.8, 1.2])
    with b1:
        if st.button("Buat Semua Subtitle SRT Sekaligus", type="primary", use_container_width=True, key="exp_all_srt"):
            try:
                with open(cache_transcript, "r", encoding="utf-8") as ft:
                    td = json.load(ft)
                generate_srt_capcut_id(td, ctx["srt_capcut_id_path"])
                syt = generate_srt_youtube_id(td, ctx["srt_youtube_id_path"])
                with open(ctx["srt_id_path"], "w", encoding="utf-8") as fl:
                    fl.write(syt)
                st.toast("Seluruh file SRT berhasil dibuat!")
                st.rerun()
            except Exception as e:
                st.error(f"Gagal membuat SRT: {e}")
    with b2:
        if st.button("Buka Folder Output", use_container_width=True, key="exp_open_dir"):
            open_folder_safe(ctx["output_proj_dir"])

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    t_srt, t_cc, t_yt = st.tabs(["Subtitle SRT", "Panduan CapCut", "YouTube Chapters"])

    # ── TAB 1: SUBTITLE SRT ─────────────────────────────────────────────────
    with t_srt:
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
                    f'<span style="font-size:19px;font-weight:600;">SRT CapCut (1 Baris)</span>'
                    f'{pill_html("Tersedia", "blue") if ctx["has_srt_capcut_id"] else pill_html("Belum Ada", "muted")}</div>',
                    unsafe_allow_html=True,
                )
                st.caption("Potongan kalimat pendek rapi untuk impor langsung ke timeline CapCut.")
                if ctx["has_srt_capcut_id"]:
                    with open(ctx["srt_capcut_id_path"], "r", encoding="utf-8") as f:
                        scc = f.read()
                    st.download_button("Unduh SRT CapCut", data=scc, file_name=f"{project}_capcut_id.srt", mime="text/plain", type="primary", use_container_width=True, key="dl_cc")
                else:
                    if st.button("Buat SRT CapCut", use_container_width=True, key="gen_cc_one"):
                        with open(cache_transcript, "r", encoding="utf-8") as ft:
                            generate_srt_capcut_id(json.load(ft), ctx["srt_capcut_id_path"])
                        st.rerun()

        with c2:
            with st.container(border=True):
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
                    f'<span style="font-size:19px;font-weight:600;">SRT YouTube (CC)</span>'
                    f'{pill_html("Tersedia", "blue") if ctx["has_srt_youtube_id"] else pill_html("Belum Ada", "muted")}</div>',
                    unsafe_allow_html=True,
                )
                st.caption("Takarir standar YouTube Studio untuk meningkatkan keterbacaan & jangkauan.")
                if ctx["has_srt_youtube_id"]:
                    with open(ctx["srt_youtube_id_path"], "r", encoding="utf-8") as f:
                        syt_c = f.read()
                    st.download_button("Unduh SRT YouTube", data=syt_c, file_name=f"{project}_youtube_id.srt", mime="text/plain", type="primary", use_container_width=True, key="dl_yt")
                else:
                    if st.button("Buat SRT YouTube", use_container_width=True, key="gen_yt_one"):
                        with open(cache_transcript, "r", encoding="utf-8") as ft:
                            syt = generate_srt_youtube_id(json.load(ft), ctx["srt_youtube_id_path"])
                        with open(ctx["srt_id_path"], "w", encoding="utf-8") as fl:
                            fl.write(syt)
                        st.rerun()

        if ctx["has_srt_adaptive"]:
            with st.container(border=True):
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
                    f'<span style="font-size:19px;font-weight:600;">SRT Kinetik Adaptif (1–2 Kata)</span>'
                    f'{pill_html("Whisper GPU Turbo", "dark")}</div>',
                    unsafe_allow_html=True,
                )
                st.caption("Dihasilkan otomatis oleh engine Whisper GPU Turbo — ideal untuk teks dinamis Shorts/Reels.")
                with open(ctx["srt_adaptive_path"], "r", encoding="utf-8-sig") as fa:
                    sad = fa.read()
                st.download_button("Unduh SRT Kinetik Adaptif", data=sad, file_name=f"{project}_capcut_adaptive.srt", mime="text/plain", use_container_width=True, key="dl_ad")

    # ── TAB 2: PANDUAN CAPCUT OFFLINE ───────────────────────────────────────
    with t_cc:
        clips_key = ctx["clips_key"]
        capcut_key = ctx["capcut_key"]
        cur_clips = st.session_state.get(clips_key) or load_timeline_clips(project)
        if cur_clips:
            st.session_state[clips_key] = cur_clips

        if not cur_clips:
            render_notice("Susun timeline di **2. Timeline** terlebih dahulu untuk membuat panduan CapCut.")
        else:
            if capcut_key not in st.session_state:
                st.session_state[capcut_key] = load_capcut_guide(project, "temp")
            guide = st.session_state.get(capcut_key)

            td_full = {}
            if os.path.exists(cache_transcript):
                try:
                    with open(cache_transcript, "r", encoding="utf-8") as ftr:
                        td_full = json.load(ftr)
                except Exception:
                    td_full = {}

            yt_chap_path = os.path.join(ctx["output_proj_dir"], f"{project}_youtube_chapters.txt")
            chapters_txt = ""
            if os.path.exists(yt_chap_path):
                try:
                    with open(yt_chap_path, "r", encoding="utf-8") as fc:
                        chapters_txt = fc.read()
                except Exception:
                    pass

            with st.container(border=True):
                pg1, pg2, pg3 = st.columns([1.6, 1.2, 1.0], vertical_alignment="bottom")
                with pg1:
                    pacing_choice = st.selectbox(
                        "Ritme Penempatan Arahan (Tidak Beruntun)",
                        [
                            "Seimbang (Jarak ~45–75 detik · Rekomendasi)",
                            "Padat (Jarak ~25–50 detik)",
                            "Minimalis (Jarak ~75–120 detik)",
                        ],
                        index=0,
                        key=f"cc_pacing_{project}",
                    )
                with pg2:
                    btn_lbl = "Buat Ulang Panduan Pintar" if guide else "Buat Panduan CapCut Pintar"
                    if st.button(btn_lbl, type="primary", use_container_width=True, key=f"gen_cc_guide_{project}"):
                        p_arg = "padat" if "Padat" in pacing_choice else ("minimalis" if "Minimalis" in pacing_choice else "seimbang")
                        gen = auto_generate_capcut_guide(
                            cur_clips,
                            transcript_data=td_full,
                            project_name=project,
                            pacing=p_arg,
                            chapters_text=chapters_txt,
                        )
                        st.session_state[capcut_key] = gen
                        save_capcut_guide(project, gen, "temp")
                        export_capcut_guide_markdown(project, gen, "assets")
                        st.toast(f"Panduan CapCut pintar dibuat ({len(gen)} titik strategis).")
                        st.rerun()
                with pg3:
                    done_n = sum(1 for r in guide if r.get("done")) if guide else 0
                    tot_n = len(guide) if guide else 0
                    st.markdown(
                        f"<div style='text-align:right;padding-bottom:6px;'>{pill_html(f'Selesai {done_n}/{tot_n}', 'blue' if tot_n else 'muted')}</div>",
                        unsafe_allow_html=True,
                    )

            if not guide:
                render_notice("Klik **Buat Panduan CapCut Pintar** di atas untuk menyusun titik sisipan teks data, judul babak, dan kata kunci foto arsip berjarak.")
            else:
                g1, g2 = st.columns([1.6, 1.2], vertical_alignment="center")
                with g1:
                    fcc = st.radio("Filter", ["Semua", "Belum", "Selesai"], horizontal=True, key=f"fcc_{project}", label_visibility="collapsed")
                with g2:
                    if st.button("Simpan ke panduan-capcut.md", use_container_width=True, key="save_cc_md"):
                        save_capcut_guide(project, guide, "temp")
                        md_p = export_capcut_guide_markdown(project, guide, "assets")
                        st.toast(f"Tersimpan: {md_p}")

                gdf = pd.DataFrame(guide)
                for col, fb in [
                    ("menit", "00:00"),
                    ("jenis_aksi", "Arahan Visual"),
                    ("keyword_foto_asli", ""),
                    ("teks_caption_foto", ""),
                    ("cuplikan_narasi", ""),
                    ("done", False),
                ]:
                    if col not in gdf.columns:
                        gdf[col] = fb
                disp = gdf if fcc == "Semua" else gdf[gdf["done"] == (fcc == "Selesai")]

                edited = st.data_editor(
                    disp[["menit", "done", "jenis_aksi", "teks_overlay", "keyword_foto_asli", "teks_caption_foto", "cuplikan_narasi", "gambar"]],
                    hide_index=True,
                    column_config={
                        "menit": st.column_config.TextColumn("Menit", disabled=True, width="small", pinned=True),
                        "done": st.column_config.CheckboxColumn("Selesai", width="small", pinned=True),
                        "jenis_aksi": st.column_config.TextColumn("Jenis Aksi", disabled=True, width="medium"),
                        "teks_overlay": st.column_config.TextColumn("Teks Overlay", width="medium"),
                        "keyword_foto_asli": st.column_config.TextColumn("Kata Kunci Google Foto", width="large"),
                        "teks_caption_foto": st.column_config.TextColumn("Caption Foto", width="medium"),
                        "cuplikan_narasi": st.column_config.TextColumn("Konteks Narasi", disabled=True, width="large"),
                        "gambar": st.column_config.TextColumn("Gambar Aktif", disabled=True, width="medium"),
                    },
                    use_container_width=True,
                    height=390,
                    num_rows="fixed",
                    key=f"cc_ed_{project}",
                )
                if edited is not None:
                    chg = False
                    for rd in edited.to_dict(orient="records"):
                        mi = next(
                            (
                                r for r in guide
                                if r.get("menit") == rd.get("menit") and r.get("gambar") == rd.get("gambar")
                            ),
                            None,
                        )
                        if mi:
                            for fld in ["done", "teks_overlay", "keyword_foto_asli", "teks_caption_foto"]:
                                if mi.get(fld) != rd.get(fld):
                                    mi[fld] = rd.get(fld)
                                    chg = True
                    if chg:
                        st.session_state[capcut_key] = guide
                        save_capcut_guide(project, guide, "temp")
                        export_capcut_guide_markdown(project, guide, "assets")

    # ── TAB 3: YOUTUBE CHAPTERS ─────────────────────────────────────────────
    with t_yt:
        with st.container(border=True):
            render_youtube_chapters_panel(ctx, key_suffix="s4")

    render_step_pager(4)
