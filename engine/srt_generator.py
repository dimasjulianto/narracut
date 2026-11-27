"""
engine/srt_generator.py
=======================
100% Local Subtitle & Chapter Generator:
- CapCut 1-line SRT and YouTube natural SRT from Whisper word timestamps
- Dynamic word-by-word highlighted ASS subtitles for vertical 9:16 Shorts/Reels
- Delegation to local Indonesian documentary NLP for YouTube Chapters
"""

import os
import re
from typing import List, Dict, Any, Optional


# ---------------------------------------------------------------------------
# SRT Timestamp and Formatting Helpers
# ---------------------------------------------------------------------------

def _srt_timestamp(seconds: float) -> str:
    """Convert float seconds to exact SRT timestamp format: HH:MM:SS,mmm (overflow-safe)."""
    total_ms = max(0, int(round(float(seconds) * 1000)))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _wrap_srt_line(text: str, max_chars: int = 42, max_lines: Optional[int] = None) -> str:
    """
    Wrap long text into clean lines. Never truncates or drops words.
    If max_lines is None, keeps all lines.
    """
    text = text.strip()
    if len(text) <= max_chars:
        return text
    words = text.split()
    lines = []
    current = []
    for w in words:
        if sum(len(x) + 1 for x in current) + len(w) > max_chars and current:
            lines.append(" ".join(current))
            current = [w]
        else:
            current.append(w)
    if current:
        lines.append(" ".join(current))
    if max_lines and len(lines) > max_lines:
        return "\n".join(lines[:max_lines])
    return "\n".join(lines)


def build_capcut_srt_from_words(
    words: List[Dict[str, Any]],
    max_words: int = 7,
    max_chars: int = 38,
    max_dur: float = 3.0
) -> str:
    """
    Generate STRICTLY 1-LINE (single line, no \n) subtitles for CapCut.
    Paces smoothly with the narrator's vocal cadence (3-7 words per line).
    100% synchronized with word timestamps. Zero dropped words.
    """
    if not words:
        return ""

    entries = []
    counter = 1
    cur_words = []
    cur_start = None
    cur_end = None

    def flush():
        nonlocal counter, cur_words, cur_start, cur_end
        if not cur_words or cur_start is None:
            return
        line = " ".join(w["word"] for w in cur_words).strip()
        line = re.sub(r"\s+", " ", line).replace("\n", " ").strip()
        if line:
            entries.append({
                "num": counter,
                "start": cur_start,
                "end": max(cur_end, cur_start + 0.3),
                "text": line
            })
            counter += 1
        cur_words = []
        cur_start = None
        cur_end = None

    for w in words:
        ws = w.get("start", 0.0)
        we = w.get("end", ws + 0.3)
        wt = w.get("word", "").strip()
        if not wt:
            continue

        if cur_start is None:
            cur_start = ws
            cur_end = we
            cur_words = [w]
        else:
            cand_len = sum(len(x.get("word", "")) for x in cur_words) + len(cur_words) + len(wt)
            dur = we - cur_start
            prev_wt = cur_words[-1].get("word", "")
            ends_punct = prev_wt.endswith((".", "!", "?", ",", ";", ":", "..."))
            gap = ws - cur_end

            # Flush condition for CapCut 1-baris
            if (len(cur_words) >= max_words or
                cand_len > max_chars or
                dur > max_dur or
                gap > 0.6 or
                (ends_punct and dur >= 1.5)):
                flush()
                cur_start = ws
                cur_end = we
                cur_words = [w]
            else:
                cur_words.append(w)
                cur_end = we

    flush()

    # Smooth minor gaps (<= 0.28s) between consecutive blocks to avoid visual subtitle flicker
    for i in range(len(entries) - 1):
        g = entries[i + 1]["start"] - entries[i]["end"]
        if 0 < g <= 0.28:
            entries[i]["end"] = entries[i + 1]["start"]

    srt_blocks = []
    for e in entries:
        srt_blocks.append(
            f"{e['num']}\n"
            f"{_srt_timestamp(e['start'])} --> {_srt_timestamp(e['end'])}\n"
            f"{e['text']}\n"
        )
    return "\n".join(srt_blocks)


def build_youtube_srt_from_words(
    words: List[Dict[str, Any]],
    max_words: int = 11,
    max_chars: int = 46,
    max_dur: float = 4.2
) -> str:
    """
    Generate natural 1-line sentence/clause subtitles for YouTube.
    100% accurate synchronization, never truncates words.
    """
    if not words:
        return ""

    entries = []
    counter = 1
    cur_words = []
    cur_start = None
    cur_end = None

    def flush():
        nonlocal counter, cur_words, cur_start, cur_end
        if not cur_words or cur_start is None:
            return
        line = " ".join(w["word"] for w in cur_words).strip()
        line = re.sub(r"\s+", " ", line).replace("\n", " ").strip()
        if line:
            entries.append({
                "num": counter,
                "start": cur_start,
                "end": max(cur_end, cur_start + 0.4),
                "text": line
            })
            counter += 1
        cur_words = []
        cur_start = None
        cur_end = None

    for w in words:
        ws = w.get("start", 0.0)
        we = w.get("end", ws + 0.3)
        wt = w.get("word", "").strip()
        if not wt:
            continue

        if cur_start is None:
            cur_start = ws
            cur_end = we
            cur_words = [w]
        else:
            cand_len = sum(len(x.get("word", "")) for x in cur_words) + len(cur_words) + len(wt)
            dur = we - cur_start
            prev_wt = cur_words[-1].get("word", "")
            ends_sentence = prev_wt.endswith((".", "!", "?"))
            ends_clause = prev_wt.endswith((",", ";", ":", "..."))
            gap = ws - cur_end

            # Flush condition for YouTube
            if ((ends_sentence and dur >= 1.8) or
                (ends_clause and dur >= 2.5) or
                len(cur_words) >= max_words or
                cand_len > max_chars or
                dur > max_dur or
                gap > 0.8):
                flush()
                cur_start = ws
                cur_end = we
                cur_words = [w]
            else:
                cur_words.append(w)
                cur_end = we

    flush()

    # Smooth minor gaps (<= 0.28s) between consecutive blocks
    for i in range(len(entries) - 1):
        g = entries[i + 1]["start"] - entries[i]["end"]
        if 0 < g <= 0.28:
            entries[i]["end"] = entries[i + 1]["start"]

    srt_blocks = []
    for e in entries:
        srt_blocks.append(
            f"{e['num']}\n"
            f"{_srt_timestamp(e['start'])} --> {_srt_timestamp(e['end'])}\n"
            f"{e['text']}\n"
        )
    return "\n".join(srt_blocks)


def build_srt_from_segments(segments: List[Dict[str, Any]], max_gap: float = 6.0) -> str:
    """Group segments into natural sentence subtitles for YouTube without dropping text."""
    if not segments:
        return ""

    entries = []
    counter = 1
    group_start = None
    group_end = None
    group_texts = []

    def flush_group():
        nonlocal counter, group_start, group_end, group_texts
        if not group_texts or group_start is None:
            return
        combined = " ".join(group_texts).strip()
        combined = re.sub(r"\s+", " ", combined).replace("\n", " ").strip()
        entries.append(
            f"{counter}\n"
            f"{_srt_timestamp(group_start)} --> {_srt_timestamp(group_end)}\n"
            f"{combined}\n"
        )
        counter += 1
        group_start = None
        group_end = None
        group_texts = []

    for seg in segments:
        seg_start = seg.get("start", 0.0)
        seg_end = seg.get("end", 0.0)
        seg_text = seg.get("text", "").strip()
        if not seg_text:
            continue

        if group_start is None:
            group_start = seg_start
            group_end = seg_end
            group_texts = [seg_text]
        else:
            duration_so_far = seg_end - group_start
            ends_sentence = seg_text.endswith((".", "!", "?", "..."))
            if duration_so_far > max_gap or (ends_sentence and duration_so_far > 2.5):
                group_texts.append(seg_text)
                group_end = seg_end
                flush_group()
            else:
                group_texts.append(seg_text)
                group_end = seg_end

    flush_group()
    return "\n".join(entries)


# ---------------------------------------------------------------------------
# Dynamic Word-by-Word Subtitle Generator (ASS) for Shorts / Reels
# ---------------------------------------------------------------------------

def _ass_timestamp(seconds: float) -> str:
    """Format seconds into ASS timestamp: H:MM:SS.cc"""
    cs = int(round((seconds % 1) * 100))
    if cs >= 100:
        cs = 99
    s = int(seconds)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def generate_dynamic_ass_subtitles(
    words: List[Dict[str, Any]],
    output_ass_path: Optional[str] = None,
    style: str = "tiktok_bold",
    target_w: int = 1080,
    target_h: int = 1920
) -> str:
    """
    Generates dynamic word-by-word highlighted ASS subtitle file for vertical Shorts / Reels.
    Active word is highlighted in real-time as spoken by narrator.
    Styles:
      - 'tiktok_bold': Impact Bold, white text, active word glowing gold (&H0000E5FF), black outline
      - 'neon_green': Impact Bold, white text, active word glowing neon green (&H0033FF00), black outline
      - 'clean_minimal': Arial Bold, white text with soft shadow
    """
    if not words:
        return ""

    style_key = (style or "tiktok_bold").lower().strip()
    if "neon" in style_key or "green" in style_key or "hormozi" in style_key:
        active_color = "&H0033FF00"
        style_name = "NeonGreen"
    elif "minimal" in style_key or "clean" in style_key:
        active_color = None
        style_name = "CleanMinimal"
    else:  # default tiktok_bold
        active_color = "&H0000E5FF"
        style_name = "TikTokBold"

    # Group words into short punchy phrases (3-5 words, max 26 chars for vertical readability)
    phrases = []
    cur_phrase = []
    cur_chars = 0
    cur_start = None

    for w in words:
        wt = w.get("word", "").strip()
        if not wt:
            continue
        ws = w.get("start", 0.0)
        we = w.get("end", ws + 0.3)

        if not cur_phrase:
            cur_phrase = [w]
            cur_chars = len(wt)
            cur_start = ws
        else:
            prev_wt = cur_phrase[-1].get("word", "")
            gap = ws - cur_phrase[-1].get("end", ws)
            ends_punct = prev_wt.endswith((".", "!", "?", ",", ";", ":", "..."))
            dur_so_far = we - cur_start

            if len(cur_phrase) >= 5 or (cur_chars + len(wt) + 1) > 26 or gap > 0.45 or dur_so_far > 2.6 or (ends_punct and len(cur_phrase) >= 3):
                phrases.append(cur_phrase)
                cur_phrase = [w]
                cur_chars = len(wt)
                cur_start = ws
            else:
                cur_phrase.append(w)
                cur_chars += len(wt) + 1

    if cur_phrase:
        phrases.append(cur_phrase)

    # Build ASS events
    dialogue_lines = []
    for phrase in phrases:
        k = len(phrase)
        p_start = phrase[0].get("start", 0.0)
        p_end = phrase[-1].get("end", p_start + 0.4)

        for j in range(k):
            w_curr = phrase[j]
            w_start = w_curr.get("start", p_start)
            if j < k - 1:
                w_next = phrase[j + 1]
                w_end = max(w_start + 0.12, w_next.get("start", w_start + 0.12))
            else:
                w_end = max(w_start + 0.12, p_end)

            # Build line text with active word highlight
            word_tokens = []
            for idx, w_item in enumerate(phrase):
                txt = w_item.get("word", "").strip()
                if active_color and idx == j:
                    word_tokens.append(f"{{\\c{active_color}&}}{txt}{{\\c&H00FFFFFF&}}")
                else:
                    word_tokens.append(txt)

            line_text = " ".join(word_tokens)
            dialogue_lines.append(
                f"Dialogue: 0,{_ass_timestamp(w_start)},{_ass_timestamp(w_end)},{style_name},,0,0,0,,{line_text}"
            )

    margin_v = 420 if target_h >= 1600 else 240
    font_sz = 72 if target_h >= 1600 else 46
    min_font_sz = 64 if target_h >= 1600 else 40

    ass_header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {target_w}
PlayResY: {target_h}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: TikTokBold,Impact,{font_sz},&H00FFFFFF,&H0000E5FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,40,40,{margin_v},1
Style: NeonGreen,Impact,{font_sz},&H00FFFFFF,&H0033FF00,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,40,40,{margin_v},1
Style: CleanMinimal,Arial,{min_font_sz},&H00FFFFFF,&H00FFFFFF,&H00000000,&H60000000,-1,0,0,0,100,100,0,0,1,3,2,2,40,40,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""" + "\n".join(dialogue_lines) + "\n"

    if output_ass_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_ass_path)), exist_ok=True)
        with open(output_ass_path, "w", encoding="utf-8") as f:
            f.write(ass_header)

    return ass_header


# ---------------------------------------------------------------------------
# YouTube Description Chapters / Segmen Timestamp Generator
# ---------------------------------------------------------------------------

CHAPTER_STOP_WORDS = {
    "di", "ke", "dari", "pada", "dalam", "yang", "dan", "atau", "untuk", "dengan", "oleh",
    "atas", "itu", "ini", "saat", "ketika", "waktu", "lalu", "kemudian", "maka", "sebuah",
    "seorang", "para", "suatu", "sang", "si", "adalah", "yaitu", "ialah", "ada", "tidak",
    "belum", "sudah", "telah", "akan", "bisa", "dapat", "harus", "sangat", "lebih", "paling",
    "kami", "kita", "saya", "kamu", "dia", "mereka", "nya", "ia", "pun", "lah", "kah",
    "sekitar", "tahun", "tengah", "baru", "saja", "keluar", "milik", "seperti", "banyak",
    "karena", "namun", "meski", "meskipun", "sebelum", "sesudah", "antara", "hanya", "bagi",
    "bahwa", "serta", "secara", "tanpa", "tentang", "tersebut", "menjadi", "sebagai", "peneliti",
    "mengidentifikasikannya", "tercapai", "mutlak", "kepastian", "muncul", "masehi", "kedua",
    "pertama", "ketiga", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan",
    "januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus", "september",
    "oktober", "november", "desember"
}

CHAPTER_PRIORITY_KEYWORDS = {
    "perang", "serangan", "pasukan", "kerajaan", "kaisar", "ratu", "raja", "emas", "tambang",
    "kuil", "perunggu", "kepala", "damai", "perjanjian", "romawi", "roma", "kush", "nubia",
    "amanirenas", "meroe", "mesir", "petronius", "augustus", "wilayah", "senjata", "benteng",
    "konflik", "tragedi", "sejarah", "kemenangan", "kekalahan", "kekaisaran", "arkeologi",
    "barbarossa", "invasi", "operasi", "soviet", "jerman", "nazi", "leningrad", "moskow",
    "hitler", "stalin", "malaysia", "indonesia", "sipadan", "ligitan", "sengketa", "hukum",
    "putusan", "pulau", "laut", "jawa", "sekutu", "jepang", "doorman", "sunda", "houston",
    "perth", "armada"
}


def format_chapter_title_caps(raw_text: str, index: int, total_chapters: int) -> str:
    """
    Produces a 2-3 word UPPERCASE chapter title suitable for YouTube chapters.
    Example: 'INTRO KEPALA PERUNGGU', 'TAMBANG EMAS NUBIA', 'PASUKAN KUSH ROMAWI', 'KESIMPULAN & PENUTUP'
    """
    clean_raw = re.sub(r'(\.jpgs?|\.jpeg|\.png|\.webp|\.wav|\.mp3|\.m4a|\.ogg|\.flac)+$', '', raw_text, flags=re.I).strip()
    clean_raw = re.sub(r'^(bab\s*\d+\s*[-_]?\s*|\d+[\s\.\-_]+)', '', clean_raw, flags=re.I).strip()
    raw_tokens = re.findall(r'[a-zA-Z]{3,}', clean_raw)

    if index == 0:
        # First chapter: Always formatted with INTRO + top 2 descriptive keywords
        priority_words = []
        proper_words = []
        other_words = []
        for w in raw_tokens:
            wl = w.lower()
            if wl in CHAPTER_STOP_WORDS or wl in ["intro", "pembuka", "pendahuluan"]:
                continue
            wu = w.upper()
            if wl in CHAPTER_PRIORITY_KEYWORDS:
                if wu not in priority_words:
                    priority_words.append(wu)
            elif w[0].isupper():
                if wu not in proper_words:
                    proper_words.append(wu)
            else:
                if wu not in other_words:
                    other_words.append(wu)
        chosen_intro = priority_words + proper_words + other_words
        if chosen_intro:
            return f"INTRO {' '.join(chosen_intro[:2])}"
        return "INTRO LATAR BELAKANG"

    if index == total_chapters - 1 and total_chapters >= 3:
        # Last chapter: Check if closing / conclusion words exist or no text
        words_lower = [w.lower() for w in raw_tokens]
        if not raw_tokens or any(k in words_lower for k in ["akhir", "tutup", "damai", "perjanjian", "kesimpulan", "warisan", "hasil", "makam"]):
            return "KESIMPULAN & PENUTUP"

    # Middle or normal chapters
    priority_words = []
    normal_words = []
    for w in raw_tokens:
        wl = w.lower()
        if wl in CHAPTER_STOP_WORDS:
            continue
        if wl in CHAPTER_PRIORITY_KEYWORDS or (w[0].isupper() and wl not in CHAPTER_STOP_WORDS):
            wu = w.upper()
            if wu not in priority_words:
                priority_words.append(wu)
        else:
            wu = w.upper()
            if wu not in normal_words and wu not in priority_words:
                normal_words.append(wu)

    chosen = priority_words + normal_words
    if len(chosen) >= 3:
        return f"{chosen[0]} {chosen[1]} {chosen[2]}"
    elif len(chosen) == 2:
        return f"{chosen[0]} {chosen[1]}"
    elif len(chosen) == 1:
        return f"PERISTIWA {chosen[0]}"

    # Fallback contextual titles if no text available
    fallbacks = [
        "LATAR BELAKANG KONFLIK",
        "AWAL MULA PERANG",
        "STRATEGI PERTEMPURAN",
        "PERKEMBANGAN PERISTIWA",
        "TITIK BALIK KISAH",
        "PUNCAK KETEGANGAN",
        "AKHIR DAN KESIMPULAN"
    ]
    fb_idx = min(index - 1, len(fallbacks) - 1)
    return fallbacks[max(0, fb_idx)]


def generate_youtube_chapters(
    project_name: str,
    transcript_data: Optional[Dict[str, Any]] = None,
    bab_boundaries: Optional[List[Dict[str, Any]]] = None,
    clips: Optional[List[Dict[str, Any]]] = None,
    total_duration: float = 0.0,
    output_txt_path: Optional[str] = None
) -> str:
    """Delegate YouTube Chapters generation to the 100% local Indonesian documentary NLP engine."""
    from engine.narrative_nlp import generate_smart_youtube_chapters
    return generate_smart_youtube_chapters(
        project_name=project_name,
        transcript_data=transcript_data,
        bab_boundaries=bab_boundaries,
        clips=clips,
        total_duration=total_duration,
        output_txt_path=output_txt_path,
    )


# ---------------------------------------------------------------------------
# SRT ID File Exporters
# ---------------------------------------------------------------------------

def build_capcut_srt_from_segments_fallback(
    segments: List[Dict[str, Any]],
    max_words: int = 7,
    max_chars: int = 38
) -> str:
    """
    Fallback 1-line generator when transcript has only segment timestamps without word timestamps.
    Proportionally splits segment text into clean 1-line chunks strictly under max_chars.
    """
    if not segments:
        return ""

    entries = []
    counter = 1
    for seg in segments:
        text = seg.get("text", "").strip()
        s = seg.get("start", 0.0)
        e = seg.get("end", s + 1.0)
        words = text.split()
        if not words:
            continue

        chunks = []
        cur = []
        for w in words:
            cand_len = sum(len(x) for x in cur) + len(cur) + len(w)
            if len(cur) >= max_words or cand_len > max_chars:
                if cur:
                    chunks.append(" ".join(cur))
                cur = [w]
            else:
                cur.append(w)
        if cur:
            chunks.append(" ".join(cur))

        tot_chars = max(1, sum(len(c) for c in chunks))
        dur = max(0.5, e - s)
        cur_t = s
        for c in chunks:
            fraction = len(c) / tot_chars
            c_dur = dur * fraction
            entries.append({
                "num": counter,
                "start": cur_t,
                "end": cur_t + c_dur,
                "text": c
            })
            cur_t += c_dur
            counter += 1

    srt_blocks = []
    for e in entries:
        srt_blocks.append(
            f"{e['num']}\n"
            f"{_srt_timestamp(e['start'])} --> {_srt_timestamp(e['end'])}\n"
            f"{e['text']}\n"
        )
    return "\n".join(srt_blocks)


def generate_srt_capcut_id(
    transcript_data: Dict[str, Any],
    output_path: str,
) -> str:
    """
    Generate Indonesian SRT specifically designed for CapCut.
    STRICTLY 1-LINE per subtitle block. 100% synchronized with VO words.
    """
    words = transcript_data.get("words", [])
    if not words and "segments" in transcript_data:
        # Extract word timestamps from segments if top-level words is empty
        words = [w for seg in transcript_data.get("segments", []) for w in seg.get("words", [])]

    if words:
        srt_content = build_capcut_srt_from_words(words)
    else:
        segments = transcript_data.get("segments", [])
        srt_content = build_capcut_srt_from_segments_fallback(segments)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(srt_content)
    return srt_content


def generate_srt_youtube_id(
    transcript_data: Dict[str, Any],
    output_path: str,
) -> str:
    """
    Generate Indonesian SRT specifically designed for YouTube.
    Natural 1-line clauses/sentences, 100% speech cadence synchronization.
    """
    words = transcript_data.get("words", [])
    if not words and "segments" in transcript_data:
        words = [w for seg in transcript_data.get("segments", []) for w in seg.get("words", [])]

    if words:
        srt_content = build_youtube_srt_from_words(words)
    else:
        segments = transcript_data.get("segments", [])
        srt_content = build_srt_from_segments(segments)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(srt_content)
    return srt_content


def generate_srt_id(
    transcript_data: Dict[str, Any],
    output_path: str,
) -> str:
    """Backward-compatible wrapper: Generates YouTube SRT."""
    return generate_srt_youtube_id(transcript_data, output_path)


def _words_to_segments(words: List[Dict[str, Any]], chunk_duration: float = 7.0) -> List[Dict[str, Any]]:
    segments = []
    group_words = []
    group_start = None
    group_end = None

    for w in words:
        ws = w.get("start", 0.0)
        we = w.get("end", 0.0)
        wt = w.get("word", "").strip()
        if not wt:
            continue
        if group_start is None:
            group_start = ws
        group_words.append(wt)
        group_end = we

        if we - group_start >= chunk_duration:
            segments.append({
                "start": group_start,
                "end": group_end,
                "text": " ".join(group_words),
            })
            group_words = []
            group_start = None
            group_end = None

    if group_words and group_start is not None:
        segments.append({
            "start": group_start,
            "end": group_end,
            "text": " ".join(group_words),
        })
    return segments
