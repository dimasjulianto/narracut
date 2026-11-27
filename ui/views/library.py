"""NarraCut Studio — Apple Photography-First Project Library (Beranda)."""
import os
from typing import Dict, Any

import streamlit as st

from engine.system_check import get_project_assets, get_image_thumbnail_b64
from engine.project_store import (
    get_project_disk_usage_mb,
    get_total_render_cache_mb,
    clear_all_render_caches,
    rename_project,
    delete_project,
)
from ui.components import pill_html, show_hardware_dialog
from ui.state import list_user_projects, compute_studio_completion, format_created_date


@st.cache_data(show_spinner=False, ttl=60)
def _cached_disk(proj: str) -> Dict[str, float]:
    return get_project_disk_usage_mb(proj)


@st.cache_data(show_spinner=False, ttl=30)
def _cached_total_cache() -> float:
    return get_total_render_cache_mb()


def render_library(hw: Dict[str, Any]) -> None:
    projects = list_user_projects()

    # Apple Centered Hero (SF Pro Display 52px/600 + 24px/300 airy lead, zero decorative gradients)
    st.markdown(
        '<div class="a-hero">'
        '<h1 class="a-hero-h1">NarraCut Studio.</h1>'
        '<p class="a-hero-lead">Dari gambar dan rekaman suara menjadi video sinematik siap tayang. Diproses sepenuhnya di GPU lokal Anda.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Top Utility Bar: Create Project + Search + Hardware + Cache
    with st.container(border=True):
        c_new, c_btn, c_hw, c_clean = st.columns([2.6, 1.1, 0.9, 1.0])
        with c_new:
            new_name = st.text_input(
                "Proyek Baru",
                placeholder="Nama proyek baru — contoh: SEJARAH-MAJAPAHIT",
                key="lib_new_in",
                label_visibility="collapsed",
            ).strip()
        with c_btn:
            if st.button("+ Proyek Baru", type="primary", use_container_width=True, key="lib_new_btn"):
                clean = "".join(c for c in new_name if c.isalnum() or c in "-_")
                if clean:
                    os.makedirs(os.path.join("assets", clean, "image"), exist_ok=True)
                    os.makedirs(os.path.join("assets", clean, "audio"), exist_ok=True)
                    st.session_state["selected_project"] = clean
                    st.session_state["studio_step"] = 1
                    try:
                        os.startfile(os.path.abspath(os.path.join("assets", clean, "image")))
                    except Exception:
                        pass
                    st.rerun()
                else:
                    st.error("Gunakan huruf, angka, tanda hubung (-), atau garis bawah (_).")
        with c_hw:
            if st.button("Info GPU", use_container_width=True, key="lib_hw_btn"):
                show_hardware_dialog(hw)
        with c_clean:
            total_cache_mb = _cached_total_cache()
            cache_lbl = f"Hapus Cache ({total_cache_mb:.0f} MB)" if total_cache_mb >= 1.0 else "Hapus Cache"
            if st.button(cache_lbl, use_container_width=True, key="lib_clean_btn"):
                cnt, freed = clear_all_render_caches()
                st.cache_data.clear()
                st.toast(f"{cnt} cache render dibersihkan ({freed:.1f} MB).")
                st.rerun()

    # Section Header + Pill Search
    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
    h_left, h_right = st.columns([2.2, 1.2], vertical_alignment="bottom")
    with h_left:
        st.markdown(
            f'<div class="a-tile-h2" style="font-size:28px;margin-bottom:2px;">Library Proyek</div>'
            f'<div class="a-sec-cap" style="margin-bottom:0;">{len(projects)} proyek · Diurutkan dari yang terbaru dibuat.</div>',
            unsafe_allow_html=True,
        )
    with h_right:
        search_q = st.text_input(
            "Cari proyek",
            placeholder="Cari proyek...",
            key="lib_search_in",
            label_visibility="collapsed",
        ).strip().lower()

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    filtered = [p for p in projects if not search_q or search_q in p.lower()]
    if not filtered:
        with st.container(border=True):
            st.markdown(
                '<div style="text-align:center;padding:36px 16px;">'
                '<div style="font-size:21px;font-weight:600;margin-bottom:6px;">Belum ada proyek yang cocok.</div>'
                '<div style="font-size:14px;color:#7a7a7a;">Buat proyek baru di kolom atas untuk memulai produksi.</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        return

    # Row-by-row 3-column Apple Store Utility Cards with cover image preview + product shadow
    for row_start in range(0, len(filtered), 3):
        row_projs = filtered[row_start : row_start + 3]
        cols = st.columns(3)
        for col_idx, proj in enumerate(row_projs):
            assets = get_project_assets(proj, "assets")
            done = compute_studio_completion(proj)
            n_img = len(assets.get("images", []))
            n_aud = len(assets.get("all_audio", []))
            created = format_created_date(proj)
            disk = _cached_disk(proj)

            # Cover image preview (carries Apple's single signature media drop-shadow)
            cover_b64 = ""
            if n_img > 0:
                first_img_path = os.path.join(assets["image_dir"], assets["images"][0])
                cover_b64 = get_image_thumbnail_b64(first_img_path, max_size=(420, 240))

            cover_html = (
                f'<img class="a-cover-img" src="{cover_b64}" alt="{proj}"/>'
                if cover_b64
                else '<span class="a-cover-empty">Belum ada gambar</span>'
            )

            if done[3]:
                badge = pill_html("Video Siap", "dark")
            elif done[2]:
                badge = pill_html("Timeline Siap", "blue")
            elif done[1]:
                badge = pill_html("Siap Auto-Pilot", "blue")
            else:
                badge = pill_html("Draft", "muted")

            with cols[col_idx]:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="a-cover-wrap">{cover_html}</div>'
                        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
                        f'<span style="font-size:12px;color:#7a7a7a;">{created} · {disk["total"]:.0f} MB</span>'
                        f'{badge}</div>'
                        f'<div class="a-card-title" title="{proj}">{proj}</div>'
                        f'<div class="a-card-meta">{n_img} gambar · {n_aud} track suara</div>',
                        unsafe_allow_html=True,
                    )
                    b_open, b_opt = st.columns([2.0, 1.0])
                    with b_open:
                        if st.button("Buka Studio", key=f"open_{proj}", type="primary", use_container_width=True):
                            st.session_state["selected_project"] = proj
                            st.session_state["studio_step"] = 1
                            st.rerun()
                    with b_opt:
                        with st.popover("Kelola", use_container_width=True):
                            st.caption(f"Assets {disk['assets']} MB · Temp {disk['temp']} MB · Output {disk['output']} MB")
                            rn_val = st.text_input("Nama Proyek", value=proj, key=f"rn_{proj}")
                            if st.button("Ubah Nama", key=f"rn_go_{proj}", use_container_width=True):
                                ok_r, msg_r = rename_project(proj, rn_val)
                                if ok_r:
                                    st.cache_data.clear()
                                    st.toast(msg_r)
                                    st.rerun()
                                else:
                                    st.error(msg_r)
                            st.divider()
                            chk_del = st.checkbox("Konfirmasi hapus permanen", key=f"del_c_{proj}")
                            if st.button("Hapus Proyek", key=f"del_go_{proj}", disabled=not chk_del, use_container_width=True):
                                ok_d, msg_d = delete_project(proj)
                                if ok_d:
                                    st.cache_data.clear()
                                    st.toast(msg_d)
                                    st.rerun()
                                else:
                                    st.error(msg_d)
