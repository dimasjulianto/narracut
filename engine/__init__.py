"""NarraCut Studio — Core Local GPU Production Engine."""
from engine.system_check import (
    check_ffmpeg,
    check_nvenc,
    check_cuda,
    ensure_directories,
    scan_projects,
    get_project_assets,
    get_project_created_ts,
    get_project_temp_cache_size_mb,
    delete_project_temp_cache,
    auto_number_project_images,
    natural_sort_key,
    concat_bab_audio_files,
    save_audio_order,
    load_audio_order,
    save_capcut_guide,
    load_capcut_guide,
    auto_generate_capcut_guide,
    export_capcut_guide_markdown,
    get_image_thumbnail_b64,
)
from engine.transcriber import (
    transcribe_audio,
    transcribe_multi_bab_audio,
    transcribe_audio_via_tool,
    is_transcribe_voice_available,
    get_audio_duration,
)
from engine.aligner import align_images_to_transcript
from engine.video_effects import MOTION_TYPES, MOTION_ALIASES, TRANSITION_TYPES, assign_effects_to_clips
from engine.renderer import render_project_video, render_cinematic_video, render_cinematic_direct, get_video_stream_meta
from engine.srt_generator import (
    generate_srt_capcut_id,
    generate_srt_youtube_id,
    generate_dynamic_ass_subtitles,
    generate_youtube_chapters,
)
from engine.narrative_nlp import (
    generate_smart_youtube_chapters,
    generate_smart_capcut_guide,
    smart_title_case,
)
from engine.capcut_exporter import (
    KEN_BURNS_MODES,
    detect_capcut_environment,
    list_capcut_style_templates,
    export_timeline_to_capcut,
)
