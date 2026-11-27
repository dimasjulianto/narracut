import random
from typing import List, Dict, Any, Union, Optional

MOTION_TYPES = [
    "Cinematic Zoom In (Center)",
    "Cinematic Zoom Out (Center)",
    "Pan Left to Right",
    "Pan Right to Left",
    "Tilt Up (Bottom to Top)",
    "Tilt Down (Top to Bottom)",
    "Zoom In + Pan Left",
    "Zoom In + Pan Right",
    "Zoom Out + Pan Left",
    "Zoom Out + Pan Right",
    "Dramatic Push-In (Smooth)",
    "Subtle Floating Drift"
]

# Backward compatibility aliases for existing projects and older configurations
MOTION_ALIASES = {
    "slow zoom in": "Cinematic Zoom In (Center)",
    "slow zoom out": "Cinematic Zoom Out (Center)",
    "smooth pan left to right": "Pan Left to Right",
    "smooth pan right to left": "Pan Right to Left",
    "subtle diagonal zoom": "Subtle Floating Drift",
    "dramatic snap zoom": "Dramatic Push-In (Smooth)",
    "dynamic snap zoom": "Dramatic Push-In (Smooth)",
}

TRANSITION_TYPES = [
    "fade",
    "wipeleft",
    "wiperight",
    "slideup",
    "smoothleft",
    "circleopen"
]


def compute_subpixel_motion_params(
    motion_type: str,
    duration_sec: float,
    target_w: int = 1920,
    target_h: int = 1080
) -> tuple[float, float, float, float, float, float]:
    """
    Computes exact start and end scale and translation offsets for subpixel Ken Burns motion.
    Guarantees:
    - 100% Strict Monotonicity (0 direction reversals, 0 oscillation, zero vibration).
    - 100% Boundary Coverage (0 black border gaps).
    - Floating-point subpixel accuracy.
    Returns: (s0, s1, tx0, tx1, ty0, ty1)
    """
    motion_key = (motion_type or "").strip()
    norm = MOTION_ALIASES.get(motion_key.lower(), motion_key)

    is_vertical = (target_h > target_w)
    # Default vertical focus for portrait is upper-middle (rule of thirds: 40-42%) to protect head/face framing
    default_fy = 0.42 if is_vertical else 0.50

    # Adaptive zoom delta based on duration
    delta_z = min(0.22, max(0.08, 0.05 + 0.015 * duration_sec))

    if norm == "Cinematic Zoom In (Center)":
        s0, s1 = 1.05, 1.05 + delta_z
        fx0, fx1 = 0.5, 0.5
        fy0, fy1 = default_fy, default_fy
    elif norm == "Cinematic Zoom Out (Center)":
        s0, s1 = 1.05 + delta_z, 1.05
        fx0, fx1 = 0.5, 0.5
        fy0, fy1 = default_fy, default_fy
    elif norm == "Pan Left to Right":
        s0, s1 = 1.15, 1.15
        fx0, fx1 = 0.08 if is_vertical else 0.05, 0.92 if is_vertical else 0.95
        fy0, fy1 = default_fy, default_fy
    elif norm == "Pan Right to Left":
        s0, s1 = 1.15, 1.15
        fx0, fx1 = 0.92 if is_vertical else 0.95, 0.08 if is_vertical else 0.05
        fy0, fy1 = default_fy, default_fy
    elif norm == "Tilt Up (Bottom to Top)":
        s0, s1 = 1.15, 1.15
        fx0, fx1 = 0.5, 0.5
        fy0, fy1 = 0.92, 0.08
    elif norm == "Tilt Down (Top to Bottom)":
        s0, s1 = 1.15, 1.15
        fx0, fx1 = 0.5, 0.5
        fy0, fy1 = 0.08, 0.92
    elif norm == "Zoom In + Pan Left":
        s0, s1 = 1.05, 1.05 + delta_z
        fx0, fx1 = 0.80 if is_vertical else 0.85, 0.20 if is_vertical else 0.15
        fy0, fy1 = default_fy, default_fy
    elif norm == "Zoom In + Pan Right":
        s0, s1 = 1.05, 1.05 + delta_z
        fx0, fx1 = 0.20 if is_vertical else 0.15, 0.80 if is_vertical else 0.85
        fy0, fy1 = default_fy, default_fy
    elif norm == "Zoom Out + Pan Left":
        s0, s1 = 1.05 + delta_z, 1.05
        fx0, fx1 = 0.80 if is_vertical else 0.85, 0.20 if is_vertical else 0.15
        fy0, fy1 = default_fy, default_fy
    elif norm == "Zoom Out + Pan Right":
        s0, s1 = 1.05 + delta_z, 1.05
        fx0, fx1 = 0.20 if is_vertical else 0.15, 0.80 if is_vertical else 0.85
        fy0, fy1 = default_fy, default_fy
    elif norm in ("Dramatic Push-In (Smooth)", "Dynamic Snap Zoom"):
        s0, s1 = 1.05, 1.05 + delta_z * 1.35
        fx0, fx1 = 0.5, 0.5
        fy0, fy1 = default_fy, default_fy
    elif norm == "Subtle Floating Drift":
        s0, s1 = 1.05, 1.05 + delta_z * 0.75
        fx0, fx1 = 0.40 if is_vertical else 0.35, 0.60 if is_vertical else 0.65
        fy0, fy1 = (0.50, 0.35) if is_vertical else (0.65, 0.35)
    else:  # Fallback
        s0, s1 = 1.05, 1.05 + delta_z
        fx0, fx1 = 0.5, 0.5
        fy0, fy1 = default_fy, default_fy

    W0, H0 = target_w * (s0 - 1.0), target_h * (s0 - 1.0)
    W1, H1 = target_w * (s1 - 1.0), target_h * (s1 - 1.0)

    tx0, tx1 = -W0 * fx0, -W1 * fx1
    ty0, ty1 = -H0 * fy0, -H1 * fy1

    return s0, s1, tx0, tx1, ty0, ty1


def build_zoompan_filter(
    motion_type: str,
    duration_sec: float,
    fps: int = 30
) -> str:
    """
    Build high-precision supersampled zoompan FFmpeg filter for clean master video polos.
    100% Smooth Continuous Ken Burns with Hermite Smoothstep Easing (anti-jitter, zero vibration).
    Adaptive speed scaling based on duration_sec.
    """
    num_frames = max(1, int(round(duration_sec * fps)))
    N = num_frames

    # Adaptive zoom delta:
    # Short clips (1.5 - 3s) get punchy movement (~0.08 - 0.10)
    # Medium clips (3 - 6s) get standard cinematic movement (~0.11 - 0.15)
    # Long clips (> 6s) get slow majestic drift (~0.16 - 0.22)
    delta_z = min(0.22, max(0.08, 0.05 + 0.015 * duration_sec))
    pan_z = 1.15  # 15% zoom gives ample margin for smooth horizontal/vertical pans

    # Smoothstep continuous easing curve: S(t) = 3*t^2 - 2*t^3
    # Pure continuous glide: starts gently, glides smoothly, ends gently (no jerky snaps/vibrations)
    P = f"((on/{N})*(on/{N})*(3-2*(on/{N})))"

    # Normalize motion name with fallback
    motion_key = (motion_type or "").strip()
    norm = MOTION_ALIASES.get(motion_key.lower(), motion_key)

    # Base scale & crop to 4K canvas (3840x2160) for supersampled anti-aliased subpixel rendering
    pre_filter = "scale=3840:2160:force_original_aspect_ratio=increase,crop=3840:2160"

    if norm == "Cinematic Zoom In (Center)":
        zp = f"zoompan=z='1.05+{delta_z:.3f}*{P}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':d={N}:s=1920x1080:fps={fps}"
    elif norm == "Cinematic Zoom Out (Center)":
        zp = f"zoompan=z='{1.05 + delta_z:.3f}-{delta_z:.3f}*{P}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':d={N}:s=1920x1080:fps={fps}"
    elif norm == "Pan Left to Right":
        zp = f"zoompan=z={pan_z}:x='(iw-iw/zoom)*{P}':y='(ih-ih/zoom)/2':d={N}:s=1920x1080:fps={fps}"
    elif norm == "Pan Right to Left":
        zp = f"zoompan=z={pan_z}:x='(iw-iw/zoom)*(1-{P})':y='(ih-ih/zoom)/2':d={N}:s=1920x1080:fps={fps}"
    elif norm == "Tilt Up (Bottom to Top)":
        zp = f"zoompan=z={pan_z}:x='(iw-iw/zoom)/2':y='(ih-ih/zoom)*(1-{P})':d={N}:s=1920x1080:fps={fps}"
    elif norm == "Tilt Down (Top to Bottom)":
        zp = f"zoompan=z={pan_z}:x='(iw-iw/zoom)/2':y='(ih-ih/zoom)*{P}':d={N}:s=1920x1080:fps={fps}"
    elif norm == "Zoom In + Pan Left":
        zp = f"zoompan=z='1.05+{delta_z:.3f}*{P}':x='(iw-iw/zoom)*0.5*(1-{P})':y='(ih-ih/zoom)/2':d={N}:s=1920x1080:fps={fps}"
    elif norm == "Zoom In + Pan Right":
        zp = f"zoompan=z='1.05+{delta_z:.3f}*{P}':x='(iw-iw/zoom)*(0.5+0.5*{P})':y='(ih-ih/zoom)/2':d={N}:s=1920x1080:fps={fps}"
    elif norm == "Zoom Out + Pan Left":
        zp = f"zoompan=z='{1.05 + delta_z:.3f}-{delta_z:.3f}*{P}':x='(iw-iw/zoom)*(1-{P})':y='(ih-ih/zoom)/2':d={N}:s=1920x1080:fps={fps}"
    elif norm == "Zoom Out + Pan Right":
        zp = f"zoompan=z='{1.05 + delta_z:.3f}-{delta_z:.3f}*{P}':x='(iw-iw/zoom)*{P}':y='(ih-ih/zoom)/2':d={N}:s=1920x1080:fps={fps}"
    elif norm in ("Dramatic Push-In (Smooth)", "Dynamic Snap Zoom"):
        push_delta = min(0.24, delta_z * 1.35)
        zp = f"zoompan=z='1.05+{push_delta:.3f}*{P}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':d={N}:s=1920x1080:fps={fps}"
    elif norm == "Subtle Floating Drift":
        drift_delta = min(0.12, delta_z * 0.75)
        zp = (
            f"zoompan=z='1.05+{drift_delta:.3f}*{P}':"
            f"x='(iw-iw/zoom)*(0.2+0.6*{P})':"
            f"y='(ih-ih/zoom)*(0.2+0.6*{P})':"
            f"d={N}:s=1920x1080:fps={fps}"
        )
    else:  # Fallback
        zp = f"zoompan=z='1.05+{delta_z:.3f}*{P}':x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':d={N}:s=1920x1080:fps={fps}"

    return f"{pre_filter},{zp},format=yuv420p"


COLOR_GRADE_PRESETS = [
    "Neutral Clean",
    "Moody History / War",
    "Bleach Bypass (Gritty War Cinema)",
    "Cinematic HDR Natural",
    "Warm Nostalgia / Golden Hour",
    "Vibrant Viral Pop"
]

PARTICLE_MODES = [
    "None",
    "Atmospheric Dust Motes",
    "War / Battle Embers"
]


def build_cinematic_post_filter(
    enable_letterbox: Union[bool, str] = False,
    enable_vignette: bool = False,
    enable_grain: bool = False,
    enable_hdr_clarity: bool = False,
    enable_halation: bool = False,
    enable_chromatic_aberration: bool = False,
    enable_anime_glow: bool = False,
    color_grade_preset: str = "Neutral Clean",
    has_particle_overlay: bool = False,
    particle_opacity: float = 0.40,
    letterbox_mode: Optional[str] = None,
    target_w: int = 1920,
    target_h: int = 1080
) -> tuple[str, str]:
    """
    Builds a complete, high-retention realistic/live-action cinematic filter complex graph.
    Always resets directly from clean master video polos (zero cumulative stacking).
    Dynamically adapts to target canvas resolution (e.g. 1920x1080 or 1920x960 2:1).
    Returns: (filter_complex_str, output_stream_tag)
    """
    sections = []

    # 1. Base stage: Color Grade + HDR Clarity + Chromatic Aberration
    base_chain = []
    preset_name = (color_grade_preset or "").strip()
    if "Moody History" in preset_name:
        base_chain.append("eq=contrast=1.06:brightness=0.005:saturation=0.92")
    elif "Bleach Bypass" in preset_name:
        base_chain.append("eq=contrast=1.20:brightness=-0.02:saturation=0.68,curves=all='0/0 0.25/0.18 0.75/0.82 1/1'")
    elif "Cinematic HDR Natural" in preset_name:
        base_chain.append("eq=contrast=1.08:brightness=0.01:saturation=1.05,curves=all='0/0 0.20/0.16 0.50/0.52 0.80/0.85 1/1'")
    elif "Warm Nostalgia" in preset_name or "Golden Hour" in preset_name:
        base_chain.append("eq=contrast=1.03:brightness=0.01:saturation=1.02,colorbalance=rs=0.05:gs=0.02:bs=-0.05")
    elif "Vibrant Viral Pop" in preset_name:
        base_chain.append("eq=contrast=1.08:brightness=0.01:saturation=1.12")

    if enable_hdr_clarity:
        # Contrast Adaptive Sharpening (smart micro-contrast without halo artifacts)
        # Boosted to 0.65 + unsharp for 2D/Anime line-art clarity so ink outlines are crisp and bold
        if enable_anime_glow:
            base_chain.append("cas=0.65,unsharp=3:3:0.8:3:3:0.0")
        else:
            base_chain.append("cas=0.45")

    if enable_chromatic_aberration:
        # Subtle optical glass lens dispersion at perimeter
        base_chain.append("rgbashift=rh=2:bv=-2")

    curr_stream = "[0:v]"
    if base_chain:
        sections.append(f"{curr_stream}" + ",".join(base_chain) + "[s_base]")
        curr_stream = "[s_base]"

    # 2. Specular Highlights / Halation / Bloom Glow in RGB Planar (format=gbrp)
    is_in_rgb = False
    bloom_w = max(160, target_w // 4)
    bloom_h = max(90, target_h // 4)
    if enable_halation:
        # 35mm Kodak Vision3 film halation (warm amber-red edge bleed on highlights in Planar RGB space)
        # Accelerated with pyramid downscaled blur (1/16th pixels) for high FPS
        hal_block = (
            f"{curr_stream}format=gbrp,split=2[c_base][c_hal];"
            "[c_hal]curves=all='0/0 0.65/0 0.9/0.75 1/1',"
            "colorchannelmixer=rr=1.3:rg=0.2:rb=0:gr=0.05:gg=0.2:gb=0:br=0:bg=0:bb=0,"
            f"scale={bloom_w}:{bloom_h}:flags=bilinear,"
            "gblur=sigma=4:steps=1,"
            f"scale={target_w}:{target_h}:flags=bilinear[c_glow];"
            f"[c_base][c_glow]blend=all_mode=screen:all_opacity=0.30[s_glow]"
        )
        sections.append(hal_block)
        curr_stream = "[s_glow]"
        is_in_rgb = True
    elif enable_anime_glow:
        # 3D Anime / Genshin Bloom specular highlights in RGB Planar space:
        # 1. True RGB Screen Blend: 100% immune to desaturation/graying AND zero purple chroma shift!
        # 2. Pyramid downsampled bloom: 4x faster rendering throughput
        # 3. Boosted highlight curve & opacity (0.35): gorgeous, luminous dream glow on bright anime elements
        glow_block = (
            f"{curr_stream}format=gbrp,split=2[c_base][c_hi];"
            "[c_hi]curves=all='0/0 0.58/0 0.85/0.80 1/1',"
            f"scale={bloom_w}:{bloom_h}:flags=bilinear,"
            "gblur=sigma=5:steps=1,"
            f"scale={target_w}:{target_h}:flags=bilinear[c_glow];"
            f"[c_base][c_glow]blend=all_mode=screen:all_opacity=0.35[s_glow]"
        )
        sections.append(glow_block)
        curr_stream = "[s_glow]"
        is_in_rgb = True

    # 3. Particle Overlay Blend (in RGB Planar space: preserves 100% color vibrancy with zero chroma drain)
    if has_particle_overlay:
        if not is_in_rgb:
            sections.append(f"{curr_stream}format=gbrp[s_to_rgb]")
            curr_stream = "[s_to_rgb]"
            is_in_rgb = True
        part_block = (
            f"[1:v]scale={target_w}:{target_h},format=gbrp[p_scaled];"
            f"{curr_stream}[p_scaled]blend=all_mode=screen:all_opacity={particle_opacity:.2f}[s_part]"
        )
        sections.append(part_block)
        curr_stream = "[s_part]"

    # 4. Finishing: Convert to yuv420p for Vignette, Grain, Letterbox
    post_chain = []
    if is_in_rgb:
        post_chain.append("format=yuv420p")
    if enable_vignette:
        post_chain.append("vignette=PI/5.5:eval=init")
    if enable_grain:
        post_chain.append("noise=c0s=5:allf=t+u")

    # Letterbox framing: 2:1 (Modern Univisium Streaming - subtle 60px) or 2.35:1 (CinemaScope Bioskop - 131px)
    lb_target = str(letterbox_mode or enable_letterbox or "").strip().lower()
    is_vertical = (target_h > target_w)
    is_already_widescreen = (target_h <= int(target_w * 0.52))  # e.g. 1920x960 (2:1) or 1920x816 (2.35:1)

    if not is_vertical and not is_already_widescreen:
        if ("2:1" in lb_target or "2.0" in lb_target or "univisium" in lb_target) and "none" not in lb_target:
            # 2:1 Univisium on 16:9 canvas (60px bars)
            post_chain.append("drawbox=x=0:y=0:w=iw:h=(ih-iw/2)/2:color=black:t=fill,drawbox=x=0:y=ih-(ih-iw/2)/2:w=iw:h=(ih-iw/2)/2:color=black:t=fill")
        elif ("2.35" in lb_target or "cinemascope" in lb_target) and "none" not in lb_target:
            # 2.35:1 CinemaScope on 16:9 canvas
            post_chain.append("drawbox=x=0:y=0:w=iw:h=(ih-iw/2.35)/2:color=black:t=fill,drawbox=x=0:y=ih-(ih-iw/2.35)/2:w=iw:h=(ih-iw/2.35)/2:color=black:t=fill")

    post_chain.append("format=yuv420p")

    sections.append(f"{curr_stream}" + ",".join(post_chain) + "[vout]")
    return ";".join(sections), "[vout]"


def assign_effects_to_clips(
    clips: List[Dict[str, Any]],
    is_vertical: bool = False
) -> List[Dict[str, Any]]:
    """
    Intelligently assigns smooth Ken Burns motions and transitions to clips
    based on VO narrative context and duration, with non-repeating anti-stagnation rules.
    100% Smooth Continuous movements with zero vibration or harsh snap jumps.
    Optimized for vertical 9:16 portrait video (Shorts/Reels) when is_vertical=True.
    """
    last_motion = None
    last_trans = None

    CLIMAX_KEYWORDS = {
        "tembakan", "meriam", "meletus", "tenggelam", "hancur", "torpedo",
        "karam", "serangan", "menyerah", "ancaman", "perang", "kekalahan",
        "pertempuran", "jatuh", "menyerang", "meledak", "ledakan", "krisis",
        "bahaya", "musnah", "kocar-kacir", "senjata", "diserbu", "tiba-tiba",
        "invasi", "gempuran", "hancur lebur", "ledak", "menghantam"
    }

    LANDSCAPE_KEYWORDS = {
        "kota", "wilayah", "lautan", "hamparan", "benteng", "dunia",
        "kerajaan", "pulau", "negeri", "kawasan", "gedung", "ruang",
        "istana", "perbatasan", "laut", "samudra", "selat", "daratan",
        "pegunungan", "desa", "peta", "sidang", "gedung pengadilan"
    }

    CHARACTER_KEYWORDS = {
        "pria", "wanita", "sosok", "tokoh", "presiden", "raja", "menteri",
        "jenderal", "panglima", "hakim", "ia", "dia", "pemimpin",
        "komandan", "wajah", "tatapan", "berdiri", "tersenyum", "beliau",
        "mata", "sultan", "kaisar", "pahlawan", "jaksa"
    }

    DOWNFALL_KEYWORDS = {
        "meninggal", "tewas", "gugur", "hilang", "sunyi", "kegelapan",
        "terpuruk", "misteri", "senyap", "berakhir", "terlupakan",
        "kesedihan", "lenyap", "kalah", "kecewa", "tragis", "kelam",
        "tutup usia", "gagal", "kehancuran", "berkabung"
    }

    JOURNEY_KEYWORDS = {
        "kemudian", "berjalan", "berlayar", "berpindah", "melangkah",
        "tahun demi tahun", "menuju", "perjalanan", "berikutnya", "waktu",
        "berlanjut", "berkembang", "beralih", "akhirnya", "setelah itu"
    }

    for i, clip in enumerate(clips):
        text_lower = clip.get("text", "").lower()
        duration = clip.get("duration", 4.0)

        # Context detection
        candidates = []
        if is_vertical:
            # Vertical 9:16 portrait motions (priority on majestic vertical tilt & upper-third framing)
            if any(k in text_lower for k in CLIMAX_KEYWORDS):
                candidates = ["Dramatic Push-In (Smooth)", "Tilt Up (Bottom to Top)", "Cinematic Zoom In (Center)"]
            elif any(k in text_lower for k in LANDSCAPE_KEYWORDS):
                candidates = ["Tilt Down (Top to Bottom)", "Tilt Up (Bottom to Top)", "Cinematic Zoom Out (Center)"]
            elif any(k in text_lower for k in CHARACTER_KEYWORDS):
                candidates = ["Tilt Up (Bottom to Top)", "Cinematic Zoom In (Center)", "Dramatic Push-In (Smooth)"]
            elif any(k in text_lower for k in DOWNFALL_KEYWORDS):
                candidates = ["Tilt Down (Top to Bottom)", "Cinematic Zoom Out (Center)", "Subtle Floating Drift"]
            elif any(k in text_lower for k in JOURNEY_KEYWORDS):
                candidates = ["Tilt Up (Bottom to Top)", "Subtle Floating Drift", "Cinematic Zoom In (Center)"]

            if duration < 2.8 and not candidates:
                candidates = ["Cinematic Zoom In (Center)", "Dramatic Push-In (Smooth)", "Tilt Up (Bottom to Top)"]

            fallback_pool = [
                "Tilt Up (Bottom to Top)", "Tilt Down (Top to Bottom)",
                "Cinematic Zoom In (Center)", "Dramatic Push-In (Smooth)",
                "Subtle Floating Drift", "Zoom In + Pan Right", "Zoom In + Pan Left"
            ]
        else:
            # Standard horizontal 16:9 / 2:1 motions
            if any(k in text_lower for k in CLIMAX_KEYWORDS):
                candidates = ["Dramatic Push-In (Smooth)", "Zoom In + Pan Left", "Zoom In + Pan Right"]
            elif any(k in text_lower for k in LANDSCAPE_KEYWORDS):
                candidates = ["Pan Left to Right", "Pan Right to Left", "Cinematic Zoom Out (Center)"]
            elif any(k in text_lower for k in CHARACTER_KEYWORDS):
                candidates = ["Tilt Up (Bottom to Top)", "Cinematic Zoom In (Center)", "Zoom In + Pan Left"]
            elif any(k in text_lower for k in DOWNFALL_KEYWORDS):
                candidates = ["Tilt Down (Top to Bottom)", "Cinematic Zoom Out (Center)", "Subtle Floating Drift"]
            elif any(k in text_lower for k in JOURNEY_KEYWORDS):
                candidates = ["Pan Left to Right", "Zoom In + Pan Right", "Subtle Floating Drift"]

            if duration < 2.8 and not candidates:
                candidates = ["Cinematic Zoom In (Center)", "Dramatic Push-In (Smooth)", "Zoom In + Pan Left", "Zoom In + Pan Right"]

            fallback_pool = MOTION_TYPES

        # Filter out last motion to prevent repetition
        valid_candidates = [m for m in candidates if m != last_motion]
        if valid_candidates:
            motion = random.choice(valid_candidates)
        else:
            valid_pool = [m for m in fallback_pool if m != last_motion]
            motion = random.choice(valid_pool) if valid_pool else random.choice(fallback_pool)

        clip["motion"] = motion
        last_motion = motion

        # Smart transition
        if i < len(clips) - 1:
            valid_trans = [t for t in TRANSITION_TYPES if t != last_trans]
            trans = random.choice(valid_trans)
            clip["transition"] = trans
            last_trans = trans
        else:
            clip["transition"] = "None"

    return clips
