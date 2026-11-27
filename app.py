"""
NarraCut Studio — Apple Design System Edition
Clean 2-Mode Flow:
  - Library Proyek (when no project is active)
  - 4-Step Linear Studio: 1. Media & Auto-Pilot -> 2. Timeline -> 3. Render -> 4. Ekspor
"""
import streamlit as st

st.set_page_config(
    page_title="NarraCut Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from ui.theme import inject_design_system
from ui.state import get_hardware_status, init_session_state, load_project_context
from ui.components import render_global_nav, render_studio_header_and_steps
from ui.views.library import render_library
from ui.views.step1_media import render_step1_media
from ui.views.step2_timeline import render_step2_timeline
from ui.views.step3_render import render_step3_render
from ui.views.step4_export import render_step4_export


def main() -> None:
    inject_design_system()
    hw = get_hardware_status()
    init_session_state()
    render_global_nav(hw)

    selected_project = st.session_state.get("selected_project")
    if not selected_project:
        render_library(hw)
        return

    ctx = load_project_context(selected_project, hw)
    render_studio_header_and_steps(ctx)

    step = st.session_state.get("studio_step", 1)
    handlers = {
        1: render_step1_media,
        2: render_step2_timeline,
        3: render_step3_render,
        4: render_step4_export,
    }
    handlers.get(step, render_step1_media)(ctx)


if __name__ == "__main__":
    main()
