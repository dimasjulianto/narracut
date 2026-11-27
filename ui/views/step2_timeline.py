"""Langkah 2 · Timeline (Whisper GPU CUDA FP16 + Monotonic Alignment + Clip Inspector)."""
import os
import json
import shutil
from typing import Dict, Any

import pandas as pd
import streamlit as st

from engine.system_check import concat_bab_audio_files, get_image_thumbnail_b64
from engine.transcriber import (
    transcribe_audio,
    transcribe_multi_bab_audio,
    is_transcribe_voice_available,
)
from engine.aligner import align_images_to_transcript
from engine.video_effects import MOTION_TYPES, MOTION_ALIASES, TRANSITION_TYPES, assign_effects_to_clips
from engine.project_store import save_timeline_clips, load_timeline_clips, delete_timeline_clips
from ui.components import pill_html, render_notice, render_step_pager, LiveProgressTracker
from ui.state import get_audio_duration_fast


def render_step2_timeline(ctx: Dict[str, Any]) -> None:
    project = ctx["project"]
    assets = ctx["assets"]
    clips_key = ctx["clips_key"]
    cache_transcript = ctx["cache_transcript"]
    has_cache = os.path.exists(cache_transcript)
    tool_ready = is_transcribe_voice_available()

    st.markdown(
        '<div class="a-tile-h2">Timeline & Sinkronisasi.</div>'
        '<div class="a-tile-sub">Mentranskripsi suara dengan Whisper GPU lokal lalu menyusun durasi setiap gambar secara presisi mengikuti kalimat narator.</div>',
        unsafe_allow_html=True,
    )

    if ctx["num_images"] == 0 or not ctx["has_vo"]:
        render_notice("Lengkapi gambar dan file suara terlebih dahulu di **1. Media** sebelum menyusun timeline.")
        render_step_pager(2)
        return

    with st.container(border=True):
        h_l, h_r = st.columns([2.5, 1])
        with h_l:
            eng_lbl = "Whisper GPU Turbo (CUDA 12 FP16)" if tool_ready else "Faster-Whisper Lokal"
            st.markdown(f"<div style='font-size:19px;font-weight:600;margin-bottom:4px;'>{eng_lbl}</div>", unsafe_allow_html=True)
        with h_r:
            st.markdown(
                f"<div style='text-align:right;'>{pill_html('Cache Tersedia', 'blue') if has_cache else pill_html('Belum Ditranskripsi', 'muted')}</div>",
                unsafe_allow_html=True,
            )

        c1, c2, c3 = st.columns([2.0, 1.5, 0.8], vertical_alignment="bottom")
        with c1:
            m_opts = {
                "large-v3-turbo": "Large-v3-Turbo (GPU Cepat · Rekomendasi)",
                "large-v3": "Large-v3 (Akurasi Maksimal)",
                "medium": "Medium (Seimbang)",
                "small": "Small (Ringan)",
            }
            w_model = st.selectbox("Model", list(m_opts.keys()), format_func=lambda k: m_opts[k], index=0, key="tl_model")
        with c2:
            lang = st.selectbox(
                "Bahasa Suara",
                ["id", "en"],
                format_func=lambda k: "Indonesia (--language id)" if k == "id" else "English / Auto",
                index=0,
                key="tl_lang",
            )
        with c3:
            force_cpu = st.checkbox("Mode CPU", value=not ctx["hw"]["cuda_ok"] and not tool_ready, key="tl_cpu")

        b_run, b_cache = st.columns(2)
        with b_run:
            btn_run = st.button("Transkripsi & Sinkronkan Baru", type="primary", use_container_width=True, key="btn_tr_new")
        with b_cache:
            btn_load = st.button("Muat Ulang dari Cache", disabled=not has_cache, use_container_width=True, key="btn_tr_cache")

    concat_path = os.path.join("temp", f"{project}_vo_concat.wav")
    eff_vo = ctx["get_effective_vo"]()

    if btn_run or btn_load:
        tl_stages = ["Persiapan", "Whisper GPU", "Sinkronisasi Pintar"]
        tracker = LiveProgressTracker("Menyusun Timeline · Smart Aligner v2", stages=tl_stages)
        try:
            if btn_run:
                tracker.set_stage(0, "Membersihkan cache transkrip & timeline lama...", 0.03)
                if os.path.exists(cache_transcript):
                    os.remove(cache_transcript)
                delete_timeline_clips(project)
                shutil.rmtree(os.path.join("temp", project, "clips"), ignore_errors=True)
                st.session_state.pop(clips_key, None)
                st.session_state.pop(ctx["capcut_key"], None)

            bab_b = []
            if ctx["is_multi_bab"] and ctx["vo_bab_files"]:
                cum = 0.0
                for b in ctx["vo_bab_files"]:
                    bd = get_audio_duration_fast(b["path"])
                    bab_b.append({"bab_num": b["bab_num"], "img_start": b["img_start"], "img_end": b["img_end"], "time_start": round(cum, 3), "time_end": round(cum + bd, 3), "filename": b["filename"]})
                    cum += bd

            order = st.session_state.get(ctx["audio_order_key"], list(ctx["all_audio"]))
            has_cc = os.path.exists(concat_path) and os.path.getsize(concat_path) > 0
            if not btn_load and not has_cc and len(order) > 1 and not ctx["is_multi_bab"]:
                tracker.update("Menggabungkan track suara...", 0.06, stage=0, force=True)
                bab_l = [{"path": os.path.join(ctx["audio_dir"], f), "bab_num": i + 1, "img_start": 0, "img_end": 9999, "filename": f} for i, f in enumerate(order)]
                concat_bab_audio_files(bab_l, project, "temp")
                has_cc = os.path.exists(concat_path)

            tracker.set_stage(1, "Memuat / menjalankan Whisper GPU realtime...", 0.08)

            def _tr_cb(m, p):
                tracker.update(f"[Whisper] {m}", 0.08 + p * 0.72, stage=1)

            if btn_load and has_cache:
                with open(cache_transcript, "r", encoding="utf-8") as ft:
                    t_data = json.load(ft)
                tracker.update(f"Cache transkrip dimuat ({len(t_data.get('words', []))} kata).", 0.80, stage=1, force=True)
            elif ctx["is_multi_bab"] and ctx["vo_bab_files"]:
                t_data = transcribe_multi_bab_audio(ctx["vo_bab_files"], project, w_model, lang, force_cpu, _tr_cb)
            elif has_cc:
                t_data = transcribe_audio(concat_path, project, w_model, lang, force_cpu, _tr_cb, bab_boundaries=bab_b)
            else:
                t_data = transcribe_audio(eff_vo, project, w_model, lang, force_cpu, _tr_cb, bab_boundaries=bab_b)

            tracker.set_stage(2, f"Menyinkronkan {len(assets['images'])} gambar (Prefix-Aware + Global DP)...", 0.82)

            def _al_cb(m, p):
                tracker.update(f"[Aligner] {m}", 0.82 + p * 0.17, stage=2)

            aligned = align_images_to_transcript(
                assets["images"],
                t_data.get("words", []),
                t_data.get("duration", ctx["vo_dur"]),
                t_data.get("bab_boundaries") or bab_b,
                progress_callback=_al_cb,
            )
            aligned = assign_effects_to_clips(aligned, is_vertical=ctx["is_vertical_project"])
            st.session_state[clips_key] = aligned
            save_timeline_clips(project, aligned)
            matched_n = sum(1 for c in aligned if c.get("match_status") == "matched")
            tracker.update(f"Selesai · {matched_n}/{len(aligned)} klip terkunci & tersimpan.", 1.0, stage=2, force=True)
            st.toast(f"{len(aligned)} klip berhasil disinkronkan ({matched_n} terkunci akurat).")
            st.rerun()
        except Exception as e:
            tracker.fail(str(e))
            st.error(f"Gagal menyusun timeline: {e}")

    # Auto-restore persisted timeline
    if clips_key not in st.session_state:
        saved_tl = load_timeline_clips(project)
        if saved_tl:
            st.session_state[clips_key] = saved_tl
        elif has_cache and assets["images"]:
            try:
                with open(cache_transcript, "r", encoding="utf-8") as ft2:
                    td2 = json.load(ft2)
                al2 = align_images_to_transcript(assets["images"], td2.get("words", []), td2.get("duration", ctx["vo_dur"]), td2.get("bab_boundaries", []))
                al2 = assign_effects_to_clips(al2, is_vertical=ctx["is_vertical_project"])
                st.session_state[clips_key] = al2
                save_timeline_clips(project, al2)
            except Exception:
                pass

    cur_clips = st.session_state.get(clips_key)
    if cur_clips:
        tvd = cur_clips[-1]["end"]
        avg_d = tvd / len(cur_clips)
        matched_clips = [c for c in cur_clips if c.get("match_status", "matched") == "matched" and float(c.get("match_score", 0)) >= 65.0]
        interp_clips = [c for c in cur_clips if c.get("match_status") == "interpolated"]
        low_m = sum(1 for c in cur_clips if float(c.get("match_score", 100)) < 65.0)
        avg_match = sum(float(c.get("match_score", 0)) for c in matched_clips) / max(1, len(matched_clips)) if matched_clips else 0.0

        st.markdown(
            f'<div class="a-sec-h3">Daftar Klip ({len(cur_clips)} klip · rata-rata {avg_d:.1f} detik/klip · '
            f'akurasi {avg_match:.1f}%)</div>',
            unsafe_allow_html=True,
        )
        if interp_clips:
            render_notice(
                f"**{len(matched_clips)}/{len(cur_clips)} klip** terkunci presisi (rata-rata **{avg_match:.1f}%**). "
                f"Terdapat **{len(interp_clips)} klip** berstatus *Interpolasi* (kalimat tidak ditemukan di rekaman VO, "
                f"disisipkan halus tanpa menggeser klip lain). Periksa kolom `Match %` atau tinjau di Inspektor Klip.",
                highlight=(low_m > max(5, int(len(cur_clips) * 0.1))),
            )
        elif low_m > 0:
            render_notice(f"Terdapat **{low_m} klip** dengan skor kecocokan `< 65%`. Periksa kolom `Match %` pada tabel.", highlight=True)

        for c in cur_clips:
            mc = c.get("motion", "")
            nm = MOTION_ALIASES.get(str(mc).strip().lower(), mc)
            c["motion"] = nm if nm in MOTION_TYPES else "Cinematic Zoom In (Center)"

        df = pd.DataFrame(cur_clips)
        df["menit"] = df["start"].apply(lambda s: f"{int(s // 60):02d}:{int(s % 60):02d}")
        df["preview"] = df["filename"].apply(lambda fn: get_image_thumbnail_b64(os.path.join(assets["image_dir"], fn)))
        cols_show = [c for c in ["preview", "menit", "filename", "start", "end", "duration", "match_score", "motion", "transition", "text"] if c in df.columns]

        edited_df = st.data_editor(
            df[cols_show],
            hide_index=True,
            column_config={
                "preview": st.column_config.ImageColumn("Gambar", width="small"),
                "menit": st.column_config.TextColumn("Menit", disabled=True, width="small", pinned=True),
                "filename": st.column_config.TextColumn("Nama File", disabled=True, width="medium"),
                "start": st.column_config.NumberColumn("Mulai (s)", format="%.2f"),
                "end": st.column_config.NumberColumn("Selesai (s)", format="%.2f"),
                "duration": st.column_config.NumberColumn("Durasi (s)", format="%.2f"),
                "match_score": st.column_config.NumberColumn("Match %", format="%.0f%%", disabled=True, width="small"),
                "motion": st.column_config.SelectboxColumn("Gerakan Kamera", options=MOTION_TYPES),
                "transition": st.column_config.SelectboxColumn("Transisi", options=TRANSITION_TYPES + ["None"]),
                "text": st.column_config.TextColumn("Kalimat Narasi", width="large"),
            },
            use_container_width=True,
            height=380,
            num_rows="fixed",
            key=f"tl_ed_{project}",
        )

        act1, act2, _ = st.columns([1.3, 1.5, 2.0])
        with act1:
            if st.button("Simpan Perubahan Timeline", type="primary", use_container_width=True, key="tl_save"):
                rows = edited_df.to_dict(orient="records")
                for i_r, r in enumerate(rows):
                    r.pop("preview", None)
                    r["no"] = i_r + 1
                    r["duration"] = round(max(0.5, float(r["end"]) - float(r["start"])), 3)
                    if i_r < len(cur_clips):
                        for keep_k in ("match_status", "transcript_text"):
                            if keep_k in cur_clips[i_r] and keep_k not in r:
                                r[keep_k] = cur_clips[i_r][keep_k]
                st.session_state[clips_key] = rows
                save_timeline_clips(project, rows)
                st.toast("Timeline tersimpan.")
                st.rerun()
        with act2:
            if st.button("Acak Variasi Kamera", use_container_width=True, key="tl_shuffle"):
                upd = assign_effects_to_clips(cur_clips, is_vertical=ctx["is_vertical_project"])
                st.session_state[clips_key] = upd
                save_timeline_clips(project, upd)
                st.toast("Gerakan kamera diperbarui.")
                st.rerun()

        # Clip Inspector
        with st.expander("Inspektor Klip — Ganti Gambar atau Hapus Klip"):
            labels = [f"#{c.get('no', i + 1)} · [{c['start']:.1f}s–{c['end']:.1f}s] · {c['filename'][:45]}" for i, c in enumerate(cur_clips)]
            sel_key = f"insp_sel_{project}"
            if st.session_state.get(sel_key, 0) >= len(cur_clips):
                st.session_state[sel_key] = max(0, len(cur_clips) - 1)
            sel_i = st.selectbox("Pilih Klip", range(len(cur_clips)), format_func=lambda i: labels[i], key=sel_key)
            sc = cur_clips[sel_i]
            il, ir = st.columns([1.0, 1.4])
            with il:
                ip = os.path.join(assets["image_dir"], sc["filename"])
                if os.path.exists(ip):
                    st.image(ip, use_container_width=True)
            with ir:
                st.markdown(f"**Teks Nama File:** *\"{sc.get('text', '')}\"*")
                if sc.get("transcript_text"):
                    st.markdown(f"**Transkrip VO Aktual:** *\"{sc.get('transcript_text', '')}\"*")
                st_lbl = "Terkunci Presisi" if sc.get("match_status", "matched") == "matched" else "Interpolasi (Tidak ditemukan di VO)"
                st.caption(f"Durasi: {sc['duration']:.2f} detik · Match: {sc.get('match_score', 0):.0f}% · Status: {st_lbl}")
                all_imgs = assets["images"]
                cur_pos = all_imgs.index(sc["filename"]) if sc["filename"] in all_imgs else 0
                new_img = st.selectbox("Ganti dengan gambar lain", all_imgs, index=cur_pos, key=f"sw_{project}_{sel_i}")
                sw1, sw2 = st.columns(2)
                with sw1:
                    if st.button("Ganti Gambar", type="primary", use_container_width=True, key=f"do_sw_{sel_i}"):
                        cur_clips[sel_i]["filename"] = new_img
                        st.session_state[clips_key] = cur_clips
                        save_timeline_clips(project, cur_clips)
                        st.toast("Gambar klip diganti.")
                        st.rerun()
                with sw2:
                    if st.button("Hapus Klip Ini", use_container_width=True, key=f"do_del_{sel_i}"):
                        if len(cur_clips) <= 1:
                            st.error("Tidak dapat menghapus satu-satunya klip.")
                        else:
                            ds, de = sc["start"], sc["end"]
                            if sel_i > 0:
                                cur_clips[sel_i - 1]["end"] = de
                                cur_clips[sel_i - 1]["duration"] = round(de - cur_clips[sel_i - 1]["start"], 3)
                            else:
                                cur_clips[1]["start"] = ds
                                cur_clips[1]["duration"] = round(cur_clips[1]["end"] - ds, 3)
                            cur_clips.pop(sel_i)
                            for ni, item in enumerate(cur_clips):
                                item["no"] = ni + 1
                            st.session_state[clips_key] = cur_clips
                            save_timeline_clips(project, cur_clips)
                            st.toast("Klip dihapus.")
                            st.rerun()

    render_step_pager(2)
