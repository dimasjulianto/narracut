"""
engine/narrative_nlp.py
=======================
100% Local Indonesian Documentary NLP Engine (Zero External AI APIs).
Provides:
- `generate_smart_youtube_chapters`: Proportional, topic-shift-aware Title Case YouTube chapters
  built from contiguous phrases (never scrambled isolated words).
- `generate_smart_capcut_guide`: Spaced, non-consecutive CapCut editing action planner
  filtering out stopwords/sentence-starter noise and generating contextual archival keywords.
"""
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Indonesian Linguistic Lexicons (Stopwords, Acronyms, Transition Cues)
# ---------------------------------------------------------------------------

ID_STOPWORDS = {
    "di", "ke", "dari", "pada", "dalam", "yang", "dan", "atau", "untuk", "dengan", "oleh",
    "atas", "itu", "ini", "saat", "ketika", "waktu", "lalu", "kemudian", "maka", "sebuah",
    "seorang", "para", "suatu", "sang", "si", "adalah", "yaitu", "ialah", "ada", "tidak",
    "belum", "sudah", "telah", "akan", "bisa", "dapat", "harus", "sangat", "lebih", "paling",
    "kami", "kita", "saya", "kamu", "dia", "mereka", "nya", "ia", "pun", "lah", "kah",
    "sekitar", "tengah", "baru", "saja", "keluar", "milik", "seperti", "banyak", "karena",
    "namun", "meski", "meskipun", "sebelum", "sesudah", "antara", "hanya", "bagi", "bahwa",
    "serta", "secara", "tanpa", "tentang", "tersebut", "menjadi", "sebagai", "bayangkan",
    "pernah", "semua", "seluruh", "hampir", "begitu", "mulai", "membuat", "mengirim",
    "membawa", "mengambil", "melihat", "tahu", "bukan", "juga", "tempat", "cara", "hal",
    "sesuatu", "beberapa", "sedikit", "sepuluh", "seratus", "ribu", "juta", "miliar",
    "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan",
    "pertama", "kedua", "ketiga", "keempat", "kelima", "malam", "pagi", "siang", "sore",
    "hari", "bulan", "minggu", "tahun", "tiba", "langsung", "terus", "kembali", "lagi",
    "masih", "tetap", "sedang", "sempat", "akhirnya", "sementara", "padahal", "bahkan",
    "hingga", "sampai", "sejak", "selama", "setelah", "demi", "agar", "supaya", "jika",
    "kalau", "bila", "apabila", "walaupun", "biarpun", "melainkan", "sedangkan", "sebab",
    "akibat", "rupanya", "ternyata", "justru", "memang", "tentu", "pasti", "mungkin",
    "barangkali", "seolah", "bagaikan", "layaknya", "sendiri", "sama", "lain", "lainnya",
    "tiap", "setiap", "masing", "segala", "seluruhnya", "awalnya", "dulunya", "kini",
    "sekarang", "nanti", "kelak", "disini", "disana", "disitu", "sini", "sana", "situ",
    "bawah", "depan", "belakang", "kiri", "kanan", "luar", "sisi", "bagian", "ujung",
    "jumlah", "ribuan", "puluhan", "ratusan", "belasan", "jutaan", "orang", "pihak",
    "kalangan", "sebagian", "banyaknya", "lebih", "kurang", "cukup", "terlalu", "agak",
    "makin", "semakin", "pula", "lagi", "tak", "tiada", "jangan", "bahkan", "yakni",
    "selain", "terhadap", "mengenai", "menurut", "melalui", "lewat", "sepanjang",
    "bersama", "selaku", "selama", "semenjak", "sewaktu", "tatkala", "seraya", "sambil",
    "sembari", "asal", "asalkan", "kecuali", "selagi", "hendak", "ingin", "mau", "mampu",
    "perlu", "wajib", "boleh", "patut", "layak", "haruslah", "biar", "mari", "ayo",
    "wahai", "oh", "ya", "tidaklah", "bukanlah", "apakah", "mengapa", "kenapa", "siapa",
    "dimana", "kemana", "darimana", "kapan", "bagaimana", "berapa", "mana", "itu", "inilah",
    "itulah", "disinilah", "disanalah", "disitulah", "jadi", "menjadikan", "terjadi",
    "berada", "punya", "memiliki", "mempunyai", "terdapat", "masuk", "datang", "pergi",
    "bergerak", "berjalan", "berdiri", "duduk", "tinggal", "hidup", "mati", "tewas",
    "gugur", "jatuh", "naik", "turun", "tampak", "terlihat", "terdengar", "merasa",
    "menganggap", "mengatakan", "berkata", "menyebut", "disebut", "dikenal", "dianggap",
    "memberi", "memberikan", "menerima", "mendapat", "mendapatkan", "menemukan",
    "mencari", "menggunakan", "memakai", "melakukan", "dikerjakan", "dilakukan",
    "dibuat", "dikirim", "dibawa", "diambil", "dilihat", "diketahui", "berhasil",
    "gagal", "coba", "mencoba", "berusaha", "mulai", "berhenti", "selesai", "berakhir",
    "sebuah", "sekali", "kali", "saatnya", "kalinya", "sesuai", "nyata", "benar",
    "salah", "besar", "kecil", "panjang", "pendek", "tinggi", "rendah", "jauh", "dekat",
    "lama", "cepat", "lambat", "mudah", "sulit", "berat", "ringan", "penuh", "kosong",
    "sendirian", "berdua", "bertiga", "berhari", "berbulan", "bertahun", "sangatlah",
    "malahan", "kendati", "sungguh", "betapa", "hanya", "cuma", "doang", "sekadar",
    "semata", "setidaknya", "kira", "kurang", "hampirlah", "nyaris", "pasti", "yakin",
}

TITLE_CASE_MINOR = {
    "di", "ke", "dari", "dan", "atau", "yang", "pada", "dalam", "untuk", "dengan",
    "oleh", "atas", "bagi", "tanpa", "hingga", "sampai", "tentang", "sebagai", "terhadap",
    "menuju", "antara", "vs", "&",
}

KNOWN_ACRONYMS = {
    "TNI", "AS", "US", "USA", "PBB", "UN", "NATO", "PKI", "RI", "VOC", "RAF", "USSR",
    "CIA", "KGB", "SAS", "WWII", "WWI", "PD", "AD", "AU", "AL", "KKO", "RPKAD", "KOPASSUS",
    "PRRI", "NICA", "KNIL", "BKR", "TKR", "TRI", "PETA", "BPUPKI", "PPKI", "G30S", "MPR",
    "DPR", "MI6", "OSS", "PAVN", "ARVN", "NVA", "USMC", "HQ", "POW", "DK", "NKRI", "PDRC",
}

MONTH_NAMES = {
    "januari", "februari", "maret", "april", "mei", "juni", "juli",
    "agustus", "september", "oktober", "november", "desember",
}

TOPIC_PRIORITY_WORDS = {
    "perang", "pertempuran", "serangan", "invasi", "operasi", "strategi", "jebakan",
    "pengepungan", "artileri", "benteng", "bunker", "terowongan", "logistik", "pasokan",
    "evakuasi", "kapitulasi", "menyerah", "kemenangan", "kekalahan", "tragedi", "konflik",
    "ekspedisi", "armada", "divisi", "resimen", "batalion", "komando", "jenderal", "panglima",
    "kaisar", "ratu", "raja", "krisis", "perjanjian", "diplomasi", "kejatuhan", "kehancuran",
    "pengkhianatan", "revolusi", "pemberontakan", "blokade", "pembantaian", "penyelamatan",
    "misteri", "rahasia", "keputusan", "serbuan", "barikade", "landasan", "parasut", "meriam",
    "lembah", "sejarah", "nasib", "titik", "balik", "rencana", "pertahanan", "markas",
}

DISCOURSE_SHIFT_MARKERS = (
    "namun", "sementara itu", "di sisi lain", "pada tahun", "memasuki", "akhirnya",
    "puncaknya", "akibatnya", "setelah itu", "tak lama", "beberapa bulan", "beberapa hari",
    "hari itu", "malam itu", "sejak saat", "tetapi", "ironisnya", "keesokan", "kini",
    "sayangnya", "berbeda dengan", "di balik", "ternyata",
)

NON_ENTITY_STARTERS = ID_STOPWORDS | {
    "pasukan", "tentara", "prajurit", "musuh", "perang", "pertempuran", "serangan",
    "lembah", "hutan", "gunung", "bukit", "benteng", "sungai", "laut", "kota", "desa",
    "desa", "negeri", "negara", "bangsa", "wilayah", "daerah", "kawasan", "operasi",
    "pesawat", "kapal", "meriam", "senjata", "rencana", "kesepakatan", "pasokan",
    "bantuan", "keduanya", "garis", "titik", "markas", "posisi", "pertahanan",
    "hari", "pagi", "malam", "siang", "sore", "awal", "akhir", "puncak", "hasil",
    "dunia", "sejarah", "kisah", "cerita", "situasi", "kondisi", "keadaan", "fakta",
    "fajar", "senja", "subuh", "malaikat", "neraka", "surga", "hantu", "bayangan",
    "belas", "puluh", "ratus", "suara", "tangan", "kaki", "kepala", "mata", "hati",
}

DATE_REGEX = re.compile(
    r"\b(\d{1,2}\s+(?:januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember)(?:\s+\d{4})?"
    r"|(?:januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember)\s+\d{4}"
    r"|\b(?:1[4-9]\d{2}|20[0-2]\d)\b)",
    re.IGNORECASE,
)

STAT_WITH_UNIT_REGEX = re.compile(
    r"\b(\d+(?:[.,]\d+)?(?:\s+(?:ribu|juta|miliar))?\s+"
    r"(?:persen|km|kilometer|meter|mil|ton|kapal|pesawat|meriam|tank|bunker|"
    r"batalion|divisi|resimen|pasukan|prajurit|tentara|korban|tawanan|jam|hari|"
    r"minggu|bulan|tahun|menit|detik|jiwa|nyawa|helikopter|roket|orang)"
    r"|\d+(?:[.,]\d+)?\s+(?:ribu|juta|miliar)\b)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# General Text & Formatting Utilities
# ---------------------------------------------------------------------------

def _fmt_ts(seconds: float) -> str:
    s_total = max(0, int(round(float(seconds))))
    m, s = divmod(s_total, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def smart_title_case(phrase: str) -> str:
    """Format Indonesian phrase in clean Title Case while preserving acronyms and minor connectors."""
    words = re.findall(r"[A-Za-zÀ-ÿ0-9\-&]+(?:'[A-Za-z]+)?", phrase or "")
    if not words:
        return ""
    out: List[str] = []
    last_idx = len(words) - 1
    for i, w in enumerate(words):
        raw_upper = w.upper()
        raw_lower = w.lower()
        if raw_upper in KNOWN_ACRONYMS:
            out.append(raw_upper)
        elif w.isdigit():
            out.append(w)
        elif 0 < i < last_idx and raw_lower in TITLE_CASE_MINOR:
            out.append(raw_lower)
        elif "-" in w:
            parts = [p.capitalize() if p.upper() not in KNOWN_ACRONYMS else p.upper() for p in w.split("-")]
            out.append("-".join(parts))
        else:
            out.append(w[0].upper() + w[1:].lower())
    return " ".join(out)


def _content_tokens(text: str) -> List[str]:
    toks = re.findall(r"[a-zA-ZÀ-ÿ]{3,}", (text or "").lower())
    return [t for t in toks if t not in ID_STOPWORDS]


def _build_sentences_from_transcript(
    transcript_data: Optional[Dict[str, Any]],
    clips: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Return normalized list of {'start': float, 'end': float, 'text': str} ordered chronologically."""
    sents: List[Dict[str, Any]] = []
    td = transcript_data or {}

    raw_segs = td.get("segments") or []
    if raw_segs:
        for seg in raw_segs:
            txt = re.sub(r"\s+", " ", (seg.get("text") or "").strip())
            if txt:
                st_t = float(seg.get("start", 0.0))
                en_t = max(st_t + 0.2, float(seg.get("end", st_t + 1.0)))
                sents.append({"start": st_t, "end": en_t, "text": txt})
        sents.sort(key=lambda x: x["start"])
        return sents

    raw_words = td.get("words") or []
    if raw_words:
        buf: List[str] = []
        s0: Optional[float] = None
        e0 = 0.0
        for w in raw_words:
            wt = (w.get("word") or "").strip()
            if not wt:
                continue
            ws = float(w.get("start", 0.0))
            we = float(w.get("end", ws + 0.25))
            if s0 is None:
                s0, e0, buf = ws, we, [wt]
            else:
                gap = ws - e0
                prev_end = buf[-1].endswith((".", "!", "?"))
                if (prev_end and len(buf) >= 4) or gap > 0.65 or len(buf) >= 22:
                    sents.append({"start": s0, "end": e0, "text": " ".join(buf)})
                    s0, e0, buf = ws, we, [wt]
                else:
                    buf.append(wt)
                    e0 = max(e0, we)
        if buf and s0 is not None:
            sents.append({"start": s0, "end": e0, "text": " ".join(buf)})
        return sents

    if clips:
        for c in clips:
            txt = re.sub(r"\s+", " ", (c.get("text") or "").strip())
            if txt:
                sents.append({
                    "start": float(c.get("start", 0.0)),
                    "end": float(c.get("end", float(c.get("start", 0.0)) + 3.0)),
                    "text": txt,
                })
    return sents


def _extract_project_slug_phrase(project_name: str) -> str:
    cleaned = re.sub(r"[_\-]+", " ", (project_name or "").strip())
    words = [w for w in cleaned.split() if len(w) >= 2]
    # Keep first <= 5 meaningful words from project title
    return smart_title_case(" ".join(words[:5])) if words else "Kisah Dokumenter"


def extract_topic_anchors(
    project_name: str,
    transcript_data: Optional[Dict[str, Any]] = None,
    clips: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """Identify the main topic entities/years (e.g. Dien Bien Phu, Viet Minh, Prancis, 1954)."""
    sents = _build_sentences_from_transcript(transcript_data, clips)
    pn_counts: Counter = Counter()
    year_counts: Counter = Counter()

    for s in sents:
        txt = s["text"]
        for y in re.findall(r"\b(?:1[4-9]\d{2}|20[0-2]\d)\b", txt):
            year_counts[y] += 1
        # Mid-sentence or multi-word capitalized phrases
        for idx, m in enumerate(re.finditer(r"\b([A-Z][a-zÀ-ÿ]{2,}(?:\s+[A-Z][a-zÀ-ÿ]{2,}){0,2})\b", txt)):
            cand = m.group(1).strip()
            toks = cand.lower().split()
            if all(t in NON_ENTITY_STARTERS for t in toks):
                continue
            at_start = m.start() < 2 or txt[max(0, m.start() - 2):m.start()].strip().endswith((".", "!", "?"))
            if not at_start or len(toks) >= 2:
                pn_counts[cand] += (2 if len(toks) >= 2 else 1)

    anchors: List[str] = []
    seen_lower = set()
    for ent, _ in pn_counts.most_common(6):
        el = ent.lower()
        if not any(el in x or x in el for x in seen_lower):
            anchors.append(ent)
            seen_lower.add(el)
        if len(anchors) >= 3:
            break
    if year_counts:
        top_year = year_counts.most_common(1)[0][0]
        anchors.append(top_year)

    if not anchors:
        slug_toks = [w for w in _content_tokens(re.sub(r"[_\-]+", " ", project_name or ""))]
        anchors.extend(smart_title_case(" ".join(slug_toks[:3])).split())
    return anchors


# ---------------------------------------------------------------------------
# Smart Local YouTube Chapters Generator (Title Case, Contiguous Phrases)
# ---------------------------------------------------------------------------

def _clean_phrase_edges(tokens: List[str]) -> List[str]:
    """Trim leading/trailing stopwords and meaningless fragments while keeping interior connectors intact."""
    t = list(tokens)
    while t and (t[0].lower() in ID_STOPWORDS or len(t[0]) < 2):
        t.pop(0)
    while t and (t[-1].lower() in ID_STOPWORDS or t[-1].lower() in TITLE_CASE_MINOR or len(t[-1]) < 2):
        t.pop()
    return t


def _extract_candidate_phrases(
    sentences: List[Dict[str, Any]],
    idf_map: Dict[str, float],
) -> List[Tuple[float, str]]:
    """
    Generate contiguous 2-5 word Indonesian documentary chapter titles in original word order.
    Never reorders or scrambles disconnected words.
    """
    scored: List[Tuple[float, str]] = []

    for s_idx, sent in enumerate(sentences):
        raw_txt = sent["text"]
        # Split into natural clauses at punctuation
        clauses = re.split(r"[.!?;:,]+", raw_txt)
        for c_idx, clause in enumerate(clauses):
            clause = clause.strip()
            if not clause:
                continue
            raw_tokens = re.findall(r"[A-Za-zÀ-ÿ0-9\-]+", clause)
            if len(raw_tokens) < 2:
                continue

            # Slide windows of 2..6 raw tokens to extract clean contiguous sub-phrases
            n = len(raw_tokens)
            for start in range(n):
                for length in (3, 4, 5, 2):
                    if start + length > n:
                        continue
                    win = _clean_phrase_edges(raw_tokens[start:start + length])
                    if not (2 <= len(win) <= 5):
                        continue
                    meaningful = [w for w in win if w.lower() not in ID_STOPWORDS and not w.isdigit()]
                    if len(meaningful) < 2:
                        continue
                    if len(meaningful) == 2 and all(len(w) <= 3 for w in meaningful):
                        continue

                    phrase_raw = " ".join(win)
                    phrase_titled = smart_title_case(phrase_raw)
                    if len(phrase_titled) < 10 or len(phrase_titled) > 46:
                        continue

                    # Score based on TF-IDF distinctiveness, narrative priority words, proper nouns, position
                    score = 0.0
                    for w in meaningful:
                        wl = w.lower()
                        score += idf_map.get(wl, 1.5)
                        if wl in TOPIC_PRIORITY_WORDS:
                            score += 1.6
                        # Mid-sentence capitalized proper noun boost
                        if w[0].isupper() and wl not in NON_ENTITY_STARTERS:
                            score += 1.3
                    if re.search(r"\b(?:1[4-9]\d{2}|20[0-2]\d)\b", phrase_raw):
                        score += 1.5
                    # Prefer 3-4 words natural documentary headings
                    if len(win) in (3, 4):
                        score += 1.2
                    # Slight boost for opening sentences of the chapter window
                    score += max(0.0, 1.4 - s_idx * 0.22 - c_idx * 0.15)
                    # Penalize pure stopwords ratio
                    stop_ratio = (len(win) - len(meaningful)) / len(win)
                    score -= stop_ratio * 1.8

                    scored.append((score, phrase_titled))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def generate_smart_youtube_chapters(
    project_name: str,
    transcript_data: Optional[Dict[str, Any]] = None,
    bab_boundaries: Optional[List[Dict[str, Any]]] = None,
    clips: Optional[List[Dict[str, Any]]] = None,
    total_duration: float = 0.0,
    output_txt_path: Optional[str] = None,
) -> str:
    """
    Generate professional, Title-Case YouTube Chapters 100% locally.
    - Scales chapter count smoothly with duration (~12-16 chapters for ~30-min documentaries).
    - Finds natural narrative/topic-shift timestamps aligned with pauses and clip cuts.
    - Builds titles from clean contiguous narrative phrases (no scrambled isolated words).
    """
    sents = _build_sentences_from_transcript(transcript_data, clips)
    td = transcript_data or {}

    inferred_dur = float(total_duration or 0.0)
    if inferred_dur <= 0.0:
        if td.get("words"):
            inferred_dur = float(td["words"][-1].get("end", 0.0))
        elif sents:
            inferred_dur = float(sents[-1].get("end", 0.0))
        elif clips:
            inferred_dur = float(clips[-1].get("end", 0.0))
    dur = max(inferred_dur, 60.0)

    # Richer proportional chapter target
    if dur < 240:
        target_count = 4
    elif dur < 480:
        target_count = 6
    elif dur < 900:
        target_count = max(7, min(10, round(dur / 105)))
    elif dur < 1500:
        target_count = max(10, min(13, round(dur / 120)))
    elif dur < 2400:
        target_count = max(13, min(16, round(dur / 135)))
    else:
        target_count = max(16, min(22, round(dur / 155)))

    # Build 45-second IDF buckets across transcript
    bucket_docs: Dict[int, set] = {}
    for s in sents:
        b_id = int(s["start"] // 45)
        bucket_docs.setdefault(b_id, set()).update(_content_tokens(s["text"]))
    num_buckets = max(1, len(bucket_docs))
    df_counts: Counter = Counter()
    for toks in bucket_docs.values():
        for t in toks:
            df_counts[t] += 1
    idf_map = {
        tok: math.log((num_buckets + 1.0) / (df + 0.8)) + 0.5
        for tok, df in df_counts.items()
    }

    # Pick natural transition timestamps
    chosen_times: List[float] = [0.0]
    min_gap = max(55.0, (dur / target_count) * 0.62)

    # Seed multi-bab structural anchors if valid
    seeded_anchors: List[float] = []
    if bab_boundaries and len(bab_boundaries) >= 2:
        for b in bab_boundaries[1:]:
            bt = float(b.get("time_start", 0.0))
            if 45.0 <= bt <= dur - 30.0:
                seeded_anchors.append(bt)

    def _snap_to_clip(t_val: float) -> float:
        if not clips:
            return t_val
        best_c = t_val
        best_diff = 2.6
        for c in clips:
            cs = float(c.get("start", 0.0))
            if abs(cs - t_val) < best_diff:
                best_diff = abs(cs - t_val)
                best_c = cs
        return best_c

    def _vocab_window(t0: float, t1: float) -> set:
        toks = set()
        for s in sents:
            if t0 <= s["start"] <= t1:
                toks.update(_content_tokens(s["text"]))
        return toks

    # Fill slots evenly around ideal positions, preferring bab anchors and high narrative shift scores
    ideal_targets = [dur * (i / target_count) for i in range(1, target_count)]
    for target_t in ideal_targets:
        prev_t = chosen_times[-1]
        if target_t < prev_t + min_gap * 0.85:
            continue

        # Use seeded bab anchor if near this ideal target
        near_bab = [bt for bt in seeded_anchors if abs(bt - target_t) <= (dur / target_count) * 0.45 and bt >= prev_t + min_gap and bt <= dur - 25.0]
        if near_bab:
            chosen_times.append(_snap_to_clip(near_bab[0]))
            continue

        win_half = max(25.0, (dur / target_count) * 0.42)
        best_t = None
        best_score = -1.0

        for idx, s in enumerate(sents):
            st_t = s["start"]
            if st_t < max(prev_t + min_gap, target_t - win_half) or st_t > min(dur - 25.0, target_t + win_half):
                continue
            sc = 1.0 - (abs(st_t - target_t) / (win_half + 1.0))
            if idx > 0:
                gap = st_t - sents[idx - 1]["end"]
                if gap >= 0.45:
                    sc += min(1.8, gap * 1.4)
                if sents[idx - 1]["text"].endswith((".", "!", "?")):
                    sc += 0.9
            txt_low = s["text"].lower()
            if any(txt_low.startswith(m) or f" {m} " in txt_low[:45] for m in DISCOURSE_SHIFT_MARKERS):
                sc += 1.2
            before_v = _vocab_window(st_t - 45.0, st_t)
            after_v = _vocab_window(st_t, st_t + 55.0)
            if before_v and after_v:
                jacc = len(before_v & after_v) / max(1, len(before_v | after_v))
                sc += (1.0 - jacc) * 1.4
            if sc > best_score:
                best_score = sc
                best_t = st_t

        if best_t is None:
            cand_t = max(prev_t + min_gap, min(dur - 25.0, target_t))
            if cand_t >= prev_t + min_gap * 0.85 and cand_t <= dur - 22.0:
                best_t = cand_t
        if best_t is not None:
            chosen_times.append(_snap_to_clip(best_t))

    chosen_times = sorted(set(chosen_times))
    # Build titles cleanly per time span without repeating earlier titles
    used_title_tokens: List[set] = []
    anchors = extract_topic_anchors(project_name, td, clips)
    project_theme = _extract_project_slug_phrase(project_name)
    lines: List[str] = []

    for i, t_start in enumerate(chosen_times):
        t_end = chosen_times[i + 1] if i + 1 < len(chosen_times) else dur
        ts_str = _fmt_ts(0.0 if i == 0 else t_start)

        win_sents = [s for s in sents if t_start - 1.0 <= s["start"] < min(t_end, t_start + 48.0)]
        if not win_sents and sents:
            win_sents = [s for s in sents if t_start - 1.0 <= s["start"] < t_end]

        candidates = _extract_candidate_phrases(win_sents, idf_map)

        chosen_title = ""
        for _, cand in candidates:
            cand_toks = set(_content_tokens(cand))
            if not cand_toks:
                continue
            duplicate = any(
                len(cand_toks & prev_toks) / max(1, min(len(cand_toks), len(prev_toks))) >= 0.60
                for prev_toks in used_title_tokens
            )
            if not duplicate:
                chosen_title = cand
                used_title_tokens.append(cand_toks)
                break

        if i == 0:
            if not chosen_title:
                chosen_title = anchors[0] if anchors else project_theme
            # Make sure opening chapter reads naturally with Pembuka:
            if not chosen_title.lower().startswith("pembuka"):
                open_body = chosen_title
                if anchors and anchors[0].lower() not in open_body.lower() and len(open_body.split()) <= 3:
                    open_body = f"{smart_title_case(anchors[0])} — {open_body}"
                title_final = f"Pembuka: {open_body}"
            else:
                title_final = chosen_title
        elif i == len(chosen_times) - 1 and len(chosen_times) >= 5:
            last_txt = " ".join(s["text"].lower() for s in win_sents)
            if not chosen_title:
                title_final = "Kesimpulan dan Akhir Kisah"
            elif any(k in last_txt for k in ("akhirnya", "kesimpulan", "pelajaran", "warisan", "jatuh", "menyerah", "selesai")):
                title_final = chosen_title if len(chosen_title.split()) >= 3 else f"Akhir Kisah: {chosen_title}"
            else:
                title_final = chosen_title
        else:
            if not chosen_title:
                if clips:
                    near_clip = min(clips, key=lambda c: abs(float(c.get("start", 0.0)) - t_start))
                    clip_cands = _extract_candidate_phrases([{"start": t_start, "end": t_start + 5, "text": near_clip.get("text", "")}], idf_map)
                    if clip_cands:
                        chosen_title = clip_cands[0][1]
                title_final = chosen_title or f"Babak {i}: Perkembangan Peristiwa"
            else:
                title_final = chosen_title

        lines.append(f"{ts_str} - {title_final}")

    content = "\n".join(lines) + "\n"
    if output_txt_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_txt_path)), exist_ok=True)
        with open(output_txt_path, "w", encoding="utf-8") as fw:
            fw.write(content)
    return content


# ---------------------------------------------------------------------------
# Smart Local CapCut Editing Guide (Spaced Pacing & High-Precision Entities)
# ---------------------------------------------------------------------------

def _gather_clip_context(
    clip: Dict[str, Any],
    sents: List[Dict[str, Any]],
) -> str:
    c_start = float(clip.get("start", 0.0))
    c_end = float(clip.get("end", c_start + 3.0))
    matched = [
        s["text"] for s in sents
        if s["end"] >= (c_start - 0.8) and s["start"] <= (c_end + 0.8)
    ]
    if matched:
        return re.sub(r"\s+", " ", " ".join(matched)).strip()
    return re.sub(r"\s+", " ", (clip.get("text") or "")).strip()


def _extract_verified_entities(
    text: str,
    global_pn_freq: Counter,
) -> List[str]:
    """
    Extract verified proper nouns (people, places, forces, events) while strictly rejecting
    sentence-initial stopwords or common capitalized verbs/nouns.
    """
    found: List[str] = []
    seen = set()
    for m in re.finditer(r"\b([A-Z][a-zÀ-ÿ]{2,}(?:\s+(?:de|da|van|von|al|bin|binti|[A-Z][a-zÀ-ÿ]{2,})){0,3})\b", text or ""):
        cand = m.group(1).strip()
        toks = [t for t in cand.split() if t.lower() not in {"de", "da", "van", "von", "al", "bin", "binti"}]
        if not toks:
            continue
        # Reject if all tokens are junk/stopword starters
        if all(t.lower() in NON_ENTITY_STARTERS or t.lower() in MONTH_NAMES for t in toks):
            continue
        # Trim any leading starter word if multi-word
        while len(toks) > 1 and toks[0].lower() in NON_ENTITY_STARTERS:
            toks.pop(0)
        clean_ent = " ".join(toks).strip()
        if not clean_ent or clean_ent.lower() in NON_ENTITY_STARTERS:
            continue
        at_start = m.start() < 2 or text[max(0, m.start() - 2):m.start()].strip().endswith((".", "!", "?"))
        # Single word at sentence start must appear multiple times mid-sentence across transcript
        if len(toks) == 1 and at_start and global_pn_freq.get(clean_ent.lower(), 0) < 2:
            continue
        cl = clean_ent.lower()
        if cl not in seen:
            seen.add(cl)
            found.append(clean_ent)
    return found


def generate_smart_capcut_guide(
    clips: List[Dict[str, Any]],
    transcript_data: Optional[Dict[str, Any]] = None,
    project_name: str = "",
    pacing: str = "seimbang",
    chapters_text: str = "",
) -> List[Dict[str, Any]]:
    """
    Generate spaced, non-consecutive, noise-free CapCut editing recommendations:
    - 'Teks Data / Tahun' (for verified dates, years, and unit-paired numbers)
    - 'Foto Arsip / B-Roll' (for verified named entities + rich Google Search keywords)
    - 'Judul Babak / Lower-Third' (aligned with major narrative shifts)
    """
    if not clips:
        return []

    pacing_key = (pacing or "seimbang").strip().lower()
    if "padat" in pacing_key:
        min_any, min_overlay, min_photo = 24.0, 26.0, 48.0
    elif "min" in pacing_key:
        min_any, min_overlay, min_photo = 72.0, 75.0, 115.0
    else:
        min_any, min_overlay, min_photo = 42.0, 45.0, 75.0

    sents = _build_sentences_from_transcript(transcript_data, clips)
    anchors = extract_topic_anchors(project_name, transcript_data, clips)
    anchor_topic = " ".join(anchors[:2]).strip()
    anchor_year = next((a for a in anchors if a.isdigit()), "")

    # Count recurring mid-sentence proper nouns globally
    global_pn_freq: Counter = Counter()
    for s in sents:
        txt = s["text"]
        for m in re.finditer(r"\b([A-Z][a-zÀ-ÿ]{2,})\b", txt):
            w = m.group(1)
            wl = w.lower()
            if wl in NON_ENTITY_STARTERS or wl in MONTH_NAMES:
                continue
            at_start = m.start() < 2 or txt[max(0, m.start() - 2):m.start()].strip().endswith((".", "!", "?"))
            if not at_start:
                global_pn_freq[wl] += 1

    # Parse chapter milestones for optional Lower-Third candidates
    chapter_milestones: List[Tuple[float, str]] = []
    for line in (chapters_text or "").splitlines():
        cm = re.match(r"^\s*(?:(\d+):)?(\d{1,2}):(\d{2})\s*[-–]\s*(.+)$", line.strip())
        if cm:
            hh = int(cm.group(1) or 0)
            mm = int(cm.group(2))
            ss = int(cm.group(3))
            sec_v = hh * 3600 + mm * 60 + ss
            if sec_v >= 40.0:
                chapter_milestones.append((float(sec_v), cm.group(4).strip()))

    candidates: List[Dict[str, Any]] = []

    # Candidate A: Chapter lower-thirds
    for ch_sec, ch_title in chapter_milestones:
        near_clip = min(clips, key=lambda c: abs(float(c.get("start", 0.0)) - ch_sec))
        ctx_txt = _gather_clip_context(near_clip, sents)
        candidates.append({
            "score": 8.4,
            "kind": "lower_third",
            "jenis_aksi": "Judul Babak / Lower-Third",
            "timestamp_sec": round(ch_sec, 1),
            "gambar": near_clip.get("filename", ""),
            "cuplikan_narasi": (ctx_txt[:110] + "...") if len(ctx_txt) > 110 else ctx_txt,
            "teks_overlay": ch_title.upper(),
            "keyword_foto_asli": "",
            "teks_caption_foto": "",
        })

    # Candidate B: Per-clip Data/Year overlays & Archival Photo/B-Roll recommendations
    for clip in clips:
        c_start = float(clip.get("start", 0.0))
        ctx_txt = _gather_clip_context(clip, sents)
        if not ctx_txt:
            continue
        excerpt = (ctx_txt[:115] + "...") if len(ctx_txt) > 115 else ctx_txt
        fname = clip.get("filename", "")

        dates = DATE_REGEX.findall(ctx_txt)
        stats = STAT_WITH_UNIT_REGEX.findall(ctx_txt)
        entities = _extract_verified_entities(ctx_txt, global_pn_freq)

        if dates or stats:
            badge_parts: List[str] = []
            if dates:
                badge_parts.append(re.sub(r"\s+", " ", dates[0]).strip().upper())
            if stats:
                st_clean = re.sub(r"\s+", " ", stats[0]).strip().upper()
                if st_clean not in " ".join(badge_parts):
                    badge_parts.append(st_clean)
            elif entities and len(badge_parts[0].split()) <= 2:
                badge_parts.append(entities[0].upper())

            ov_text = " · ".join(badge_parts[:2])
            if len(ov_text.split()) <= 6:
                score = 9.2 if (dates and stats) else (8.6 if stats else 7.9)
                candidates.append({
                    "score": score,
                    "kind": "overlay",
                    "jenis_aksi": "Teks Data / Tahun",
                    "timestamp_sec": round(c_start, 1),
                    "gambar": fname,
                    "cuplikan_narasi": excerpt,
                    "teks_overlay": ov_text,
                    "keyword_foto_asli": "",
                    "teks_caption_foto": "",
                })

        if entities:
            # Prefer richer multi-word entity (e.g., Vo Nguyen Giap, Dien Bien Phu, Viet Minh)
            entities_sorted = sorted(entities, key=lambda x: (len(x.split()), global_pn_freq.get(x.lower(), 0)), reverse=True)
            primary_ent = entities_sorted[0]
            # Build clean, non-redundant Google Images search keyword
            kw_parts = [primary_ent]
            for extra in anchors[:2]:
                if extra.lower() not in primary_ent.lower() and primary_ent.lower() not in extra.lower():
                    kw_parts.append(extra)
                    break
            year_hint = next((d for d in dates if re.search(r"\d{4}", d)), anchor_year)
            if year_hint and year_hint not in " ".join(kw_parts):
                kw_parts.append(year_hint)
            kw_parts.append("historical archival photo")
            photo_kw = re.sub(r"\s+", " ", " ".join(kw_parts)).strip()
            cap_foto = f"Arsip: {primary_ent}" + (f" ({year_hint})" if year_hint and year_hint not in primary_ent else "")

            sc = 8.9 if len(primary_ent.split()) >= 2 else 7.6
            if dates:
                sc += 0.5
            candidates.append({
                "score": sc,
                "kind": "photo",
                "jenis_aksi": "Foto Arsip / B-Roll",
                "timestamp_sec": round(c_start, 1),
                "gambar": fname,
                "cuplikan_narasi": excerpt,
                "teks_overlay": f"ARSIP: {primary_ent.upper()}" if len(primary_ent.split()) <= 3 else "",
                "keyword_foto_asli": photo_kw,
                "teks_caption_foto": cap_foto,
            })

    # Bucketed non-consecutive selection across timeline
    total_dur = max(float(clips[-1].get("end", 60.0)), 60.0)
    bucket_sec = min_any * 1.05
    num_buckets = max(1, int(math.ceil(total_dur / bucket_sec)))

    selected: List[Dict[str, Any]] = []
    last_any_t = -999.0
    last_overlay_t = -999.0
    last_photo_t = -999.0
    used_overlays = set()
    used_keywords = set()

    for b in range(num_buckets):
        b_start = b * bucket_sec
        b_end = (b + 1) * bucket_sec
        pool = [c for c in candidates if b_start <= c["timestamp_sec"] < b_end]
        pool.sort(key=lambda x: (-x["score"], x["timestamp_sec"]))

        for cand in pool:
            t = cand["timestamp_sec"]
            if t - last_any_t < min_any:
                continue
            if cand["kind"] in ("overlay", "lower_third") and (t - last_overlay_t < min_overlay):
                continue
            if cand["kind"] == "photo" and (t - last_photo_t < min_photo):
                continue

            ov_k = cand["teks_overlay"].lower().strip()
            kw_k = cand["keyword_foto_asli"].lower().strip()
            if ov_k and ov_k in used_overlays:
                continue
            if kw_k and kw_k in used_keywords:
                continue

            selected.append(cand)
            last_any_t = t
            if cand["kind"] in ("overlay", "lower_third"):
                last_overlay_t = t
            if cand["kind"] == "photo":
                last_photo_t = t
            if ov_k:
                used_overlays.add(ov_k)
            if kw_k:
                used_keywords.add(kw_k)
            break

    selected.sort(key=lambda x: x["timestamp_sec"])
    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(selected, 1):
        ts = _fmt_ts(item["timestamp_sec"])
        rows.append({
            "no": idx,
            "menit": ts,
            "timestamp": ts,
            "timestamp_sec": item["timestamp_sec"],
            "jenis_aksi": item["jenis_aksi"],
            "gambar": item["gambar"],
            "cuplikan_narasi": item["cuplikan_narasi"],
            "teks_overlay": item["teks_overlay"],
            "keyword_foto_asli": item["keyword_foto_asli"],
            "teks_caption_foto": item["teks_caption_foto"],
            "done": False,
        })
    return rows
