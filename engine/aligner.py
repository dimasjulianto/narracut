"""
engine/aligner.py — Smart Alignment Engine v2
=============================================
Prefix-Aware + Inverted-Index + Global Monotonic Dynamic Programming (Viterbi)
alignment of image filenames against Whisper word-level transcripts.

Key capabilities:
1. Truncation-Aware Scoring: Windows filename length limits often cut sentences
   mid-word or mid-sentence (e.g. "...perjalanan ke tim.jpg" for "...perjalanan
   ke timur Semarang."). Last-word prefix matching + prefix-clipped ordered
   character scoring scores true truncated matches at 95-100%.
2. Indonesian Spoken-Number Normalization: Symmetrically normalizes Indonesian
   number words ("dua puluh", "seribu sembilan ratus lima puluh tiga") and
   numeric digits ("20", "1953") on both filenames and Whisper transcripts.
3. Anti-Cursor-Poisoning Global Monotonic DP (Viterbi): Solves the globally
   optimal sequence alignment across all numbered clips with an explicit SKIP
   state. One or two unspoken/missing sentences in the audio can NEVER teleport
   a pointer and collapse hundreds of subsequent clips.
4. Duplicate Sentence Disambiguation: Resolves repeated phrases in the script
   by favoring natural monotonic progression.
5. Unnumbered Out-of-Order Recovery: Globally matches non-numbered filenames
   with span-deduplication and sorts them strictly by narrator timeline.
6. Anchor-Bounded Gapless Timeline: Guarantees 100% contiguous coverage from
   0.0s to total_audio_duration, automatically covering any truncated tail words
   up to the start of the next anchor clip, and smoothly interpolating skipped
   clips without drifting downstream anchors.
"""

import math
import re
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

from rapidfuzz import fuzz


# ---------------------------------------------------------------------------
# Indonesian Number Words -> Canonical Digit Conversion
# ---------------------------------------------------------------------------

_ID_UNITS: Dict[str, int] = {
    "nol": 0,
    "kosong": 0,
    "satu": 1,
    "dua": 2,
    "tiga": 3,
    "empat": 4,
    "lima": 5,
    "enam": 6,
    "tujuh": 7,
    "delapan": 8,
    "sembilan": 9,
}

_ID_SPECIALS: Dict[str, int] = {
    "sepuluh": 10,
    "sebelas": 11,
    "seratus": 100,
    "seribu": 1000,
    "sejuta": 1_000_000,
}

_ID_MULTIPLIERS: Dict[str, int] = {
    "belas": 10,
    "puluh": 10,
    "ratus": 100,
    "ribu": 1000,
    "juta": 1_000_000,
    "miliar": 1_000_000_000,
    "milyar": 1_000_000_000,
}

_ID_NUM_ALL = set(_ID_UNITS) | set(_ID_SPECIALS) | set(_ID_MULTIPLIERS)


def _collapse_indonesian_number_tokens(
    tokens: List[str],
    orig_starts: Optional[List[int]] = None,
    orig_ends: Optional[List[int]] = None,
) -> Tuple[List[str], List[int], List[int]]:
    """
    Collapse runs of Indonesian number words into canonical digit tokens while
    preserving exact (orig_start, orig_end) word index spans.
    Examples:
      ['dua', 'puluh'] -> ['20']
      ['seribu', 'sembilan', 'ratus', 'lima', 'puluh', 'tiga'] -> ['1953']
      ['sepuluh', 'ribu'] -> ['10000']
    """
    n = len(tokens)
    if orig_starts is None:
        orig_starts = list(range(n))
    if orig_ends is None:
        orig_ends = list(range(n))

    out_tokens: List[str] = []
    out_starts: List[int] = []
    out_ends: List[int] = []

    i = 0
    while i < n:
        tok = tokens[i]
        if tok not in _ID_NUM_ALL:
            out_tokens.append(tok)
            out_starts.append(orig_starts[i])
            out_ends.append(orig_ends[i])
            i += 1
            continue

        # A standalone multiplier without preceding number is not a valid number
        if tok in _ID_MULTIPLIERS:
            out_tokens.append(tok)
            out_starts.append(orig_starts[i])
            out_ends.append(orig_ends[i])
            i += 1
            continue

        # Parse maximal contiguous Indonesian number expression
        total = 0
        current = 0
        span_start = orig_starts[i]
        span_end = orig_ends[i]
        j = i
        last_kind = None  # 'unit' | 'teen' | 'ten' | 'hundred' | 'scale'

        while j < n and tokens[j] in _ID_NUM_ALL:
            t = tokens[j]

            if t in _ID_UNITS:
                val = _ID_UNITS[t]
                # Two consecutive units like "delapan tiga puluh" -> stop before "tiga"
                # so "delapan" stays "8" and "tiga puluh" becomes "30"
                if last_kind in ("unit", "teen"):
                    break
                if last_kind == "ten" and j + 1 < n and tokens[j + 1] in ("puluh", "belas", "ratus"):
                    break
                current += val
                last_kind = "unit"
            elif t == "sepuluh":
                if last_kind in ("unit", "teen", "ten"):
                    break
                current += 10
                last_kind = "ten"
            elif t == "sebelas":
                if last_kind in ("unit", "teen", "ten"):
                    break
                current += 11
                last_kind = "teen"
            elif t == "seratus":
                if last_kind in ("unit", "teen", "ten", "hundred"):
                    break
                current += 100
                last_kind = "hundred"
            elif t == "seribu":
                if total >= 1000 or last_kind in ("unit", "teen", "ten", "hundred"):
                    break
                total += 1000
                current = 0
                last_kind = "scale"
            elif t == "sejuta":
                if total >= 1_000_000 or last_kind in ("unit", "teen", "ten", "hundred"):
                    break
                total += 1_000_000
                current = 0
                last_kind = "scale"
            elif t == "belas":
                if last_kind != "unit":
                    break
                current += 10
                last_kind = "teen"
            elif t == "puluh":
                if last_kind != "unit":
                    break
                # Multiply only the last unit digit (e.g., 100 + 5 -> 100 + 50)
                unit_part = current % 10
                current = (current - unit_part) + unit_part * 10
                last_kind = "ten"
            elif t == "ratus":
                if last_kind != "unit":
                    break
                unit_part = current % 10
                current = (current - unit_part) + unit_part * 100
                last_kind = "hundred"
            elif t in ("ribu", "juta", "miliar", "milyar"):
                mult = _ID_MULTIPLIERS[t]
                if current == 0:
                    current = 1
                total += current * mult
                current = 0
                last_kind = "scale"
            else:
                break

            span_end = orig_ends[j]
            j += 1

        value = total + current
        out_tokens.append(str(value))
        out_starts.append(span_start)
        out_ends.append(span_end)
        i = j

    return out_tokens, out_starts, out_ends


# ---------------------------------------------------------------------------
# Filename & Text Cleaning / Tokenization
# ---------------------------------------------------------------------------

def clean_filename_to_text(filename: str) -> Tuple[int, bool, str]:
    """
    Extract number prefix (if present) and clean sentence text from image filename.
    Handles multiple extensions like .jpg.jpg or ..jpg and leading index numbers.
    Returns: (seq_num, has_number, clean_text)
    """
    base = re.sub(r'(\.jpgs?|\.jpeg|\.png|\.webp)+$', '', filename, flags=re.IGNORECASE).strip()

    match_num = re.match(r'^\s*(\d+)[\s\.\-_:]+', base)
    if match_num:
        seq_num = int(match_num.group(1))
        has_number = True
        text = re.sub(r'^\s*\d+[\s\.\-_:]+\s*', '', base).strip()
    else:
        seq_num = 999999
        has_number = False
        text = base

    if not text:
        text = base
    return seq_num, has_number, text


def _basic_normalize_string(text: str) -> str:
    """Lowercase, normalize thousand separators inside numbers, strip punctuation."""
    s = (text or "").lower()
    # Collapse thousand separators like 10.000 or 10,000 -> 10000
    s = re.sub(r'(?<=\d)[.,](?=\d{3}(?!\d))', '', s)
    # Replace punctuation/symbols with spaces
    s = re.sub(r'[^\w\s]', ' ', s, flags=re.UNICODE)
    return re.sub(r'\s+', ' ', s).strip()


def normalize_text_for_matching(text: str) -> str:
    """Normalize text symmetrically (including Indonesian spoken numbers -> digits)."""
    basic = _basic_normalize_string(text)
    if not basic:
        return ""
    raw_tokens = basic.split()
    canon_tokens, _, _ = _collapse_indonesian_number_tokens(raw_tokens)
    return " ".join(canon_tokens)


def _tokenize_transcript_words(
    transcript_words: List[Dict[str, Any]]
) -> Tuple[List[str], List[int], List[int]]:
    """
    Flatten transcript_words into canonical normalized tokens while keeping
    exact start/end indices into transcript_words for every canonical token.
    """
    raw_tokens: List[str] = []
    raw_starts: List[int] = []
    raw_ends: List[int] = []

    for idx, w in enumerate(transcript_words):
        cleaned = _basic_normalize_string(str(w.get("word", "")))
        if not cleaned:
            continue
        parts = cleaned.split()
        for p in parts:
            raw_tokens.append(p)
            raw_starts.append(idx)
            raw_ends.append(idx)

    return _collapse_indonesian_number_tokens(raw_tokens, raw_starts, raw_ends)


def _find_boundary_for_seq(
    seq: int,
    bab_boundaries: Optional[List[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    """Find the BAB boundary dict that covers image sequence number seq."""
    if not bab_boundaries:
        return None
    for b in bab_boundaries:
        s = b.get("img_start", 0)
        e = b.get("img_end", 0)
        if s <= seq <= e:
            return b
    return None


# ---------------------------------------------------------------------------
# Inverted Index & Prefix-Aware Ordered Scoring
# ---------------------------------------------------------------------------

def _build_token_index(tokens: List[str]) -> Tuple[Dict[str, List[int]], Dict[str, List[int]], Dict[str, float]]:
    """Build exact token index, 3-char prefix index, and IDF token weights."""
    exact_idx: Dict[str, List[int]] = defaultdict(list)
    prefix3_idx: Dict[str, List[int]] = defaultdict(list)

    for pos, tok in enumerate(tokens):
        exact_idx[tok].append(pos)
        if len(tok) >= 3:
            prefix3_idx[tok[:3]].append(pos)

    total_n = max(1, len(tokens))
    idf: Dict[str, float] = {}
    for tok, plist in exact_idx.items():
        idf[tok] = math.log((total_n + 1.0) / (len(plist) + 1.0)) + 0.5

    return exact_idx, prefix3_idx, idf


def _token_similarity(qt: str, tt: str, is_last_q: bool, q_len: int) -> float:
    """
    Compute token similarity in [0.0, 1.0] with truncation-aware prefix rule
    and Whisper phonetic typo tolerance.
    """
    if qt == tt:
        return 1.0

    # Last word of a filename may be truncated mid-word by Windows character limits
    # e.g., "tim" -> "timur", "perjalana" -> "perjalanan", "seka" -> "sekaligus"
    if is_last_q:
        if len(qt) >= 2 and tt.startswith(qt):
            return 1.0
        if len(qt) == 1 and q_len >= 5 and tt.startswith(qt):
            return 0.95

    # Minor Whisper phonetic typos (e.g., rob/rop, pantura/panturah, denyut/degnyut)
    lq, lt = len(qt), len(tt)
    if lq >= 3 and lt >= 3:
        if abs(lq - lt) <= max(2, lq // 2):
            r = fuzz.ratio(qt, tt) / 100.0
            if r >= 0.72:
                return r
            if lq == 3 and lt == 3 and r >= 0.65:
                return 0.75
    elif lq >= 2 and lt >= 2 and abs(lq - lt) <= 1:
        r = fuzz.ratio(qt, tt) / 100.0
        if r >= 0.80:
            return r

    return 0.0


def _score_ordered_prefix_span(
    q_tokens: List[str],
    q_str: str,
    tokens: List[str],
    start_tok: int,
    max_end_tok: int,
) -> Tuple[float, int]:
    """
    Order-preserving, prefix-aware alignment score of q_tokens starting at
    tokens[start_tok]. Automatically finds the best ending token index and
    scores truncated last words fairly at up to 100%.

    Returns: (score_0_to_100, best_end_tok_inclusive)
    """
    q_len = len(q_tokens)
    if q_len == 0 or start_tok >= max_end_tok:
        return 0.0, start_tok

    # Candidate window length: allow up to +3 extra inserted Whisper tokens
    max_w = min(max_end_tok - start_tok, q_len + max(2, min(4, q_len // 3)))
    if max_w <= 0:
        return 0.0, start_tok

    cand_slice = tokens[start_tok : start_tok + max_w]

    # Small ordered DP aligning q_tokens[0..q_len-1] to a prefix of cand_slice[0..max_w-1]
    # State dp[i][j] = best alignment score for first i query tokens and first j cand tokens
    # Penalties: skipping a query word = 0.0 reward; skipping a cand word = -0.18 insertion penalty
    INS_PEN = 0.18
    NEG_INF = -1e9

    dp = [[NEG_INF] * (max_w + 1) for _ in range(q_len + 1)]
    dp[0][0] = 0.0
    for i in range(1, q_len + 1):
        dp[i][0] = 0.0  # deleted query tokens earn 0
    for j in range(1, max_w + 1):
        dp[0][j] = -INS_PEN * j

    for i in range(1, q_len + 1):
        qt = q_tokens[i - 1]
        is_last = (i == q_len)
        row = dp[i]
        prev_row = dp[i - 1]
        # Band around diagonal for speed and order fidelity
        j_lo = max(1, i - 3)
        j_hi = min(max_w, i + 4)
        for j in range(j_lo, j_hi + 1):
            sim = _token_similarity(qt, cand_slice[j - 1], is_last, q_len)
            best_v = prev_row[j - 1] + sim
            # Skip query token (deletion)
            del_v = prev_row[j]
            if del_v > best_v:
                best_v = del_v
            # Skip candidate token (insertion in Whisper)
            ins_v = row[j - 1] - INS_PEN
            if ins_v > best_v:
                best_v = ins_v
            row[j] = best_v

    # Pick ending j that maximizes dp[q_len][j]
    best_j = min(q_len, max_w)
    best_dp = NEG_INF
    j_end_lo = max(1, q_len - 2)
    j_end_hi = max_w
    for j in range(j_end_lo, j_end_hi + 1):
        v = dp[q_len][j]
        if v > best_dp:
            best_dp = v
            best_j = j

    if best_dp <= 0.0:
        return 0.0, start_tok

    word_score = max(0.0, min(100.0, (best_dp / q_len) * 100.0))

    # Fast reject before char ratio if word alignment is clearly noise
    if word_score < 32.0:
        return word_score * 0.6, start_tok + best_j - 1

    # Prefix-clipped ordered character similarity
    matched_cand = cand_slice[:best_j]
    c_str = " ".join(matched_cand)
    q_last = q_tokens[-1]
    c_last = matched_cand[-1]
    if len(c_str) > len(q_str) and len(q_last) >= 1 and c_last.startswith(q_last):
        # Clip unprinted suffix of truncated final word so char_score stays fair
        c_str_cmp = c_str[: len(q_str)]
    else:
        c_str_cmp = c_str

    char_score = float(fuzz.ratio(q_str, c_str_cmp))

    # Anchor bonus/penalty for first token alignment (prevents shifting start by -1 word)
    first_sim = _token_similarity(q_tokens[0], cand_slice[0], q_len == 1, q_len)
    start_adj = 2.0 if first_sim >= 0.85 else (-4.0 if first_sim < 0.4 else 0.0)

    combined = max(0.0, min(100.0, 0.60 * word_score + 0.40 * char_score + start_adj))
    return combined, start_tok + best_j - 1


def _find_candidates_for_query(
    q_tokens: List[str],
    q_str: str,
    tokens: List[str],
    exact_idx: Dict[str, List[int]],
    prefix3_idx: Dict[str, List[int]],
    idf: Dict[str, float],
    base_start: int,
    base_end: int,
    expected_pos: Optional[int] = None,
    max_candidates: int = 14,
    min_cand_score: float = 48.0,
) -> List[Tuple[int, int, float]]:
    """
    Use inverted index rare-word voting + local expectation probes to gather
    and score Top-K non-overlapping peak candidates (start_tok, end_tok, score).
    """
    q_len = len(q_tokens)
    if q_len == 0 or base_start >= base_end:
        return []

    votes: Dict[int, float] = defaultdict(float)

    for k, qt in enumerate(q_tokens):
        is_last = (k == q_len - 1)
        w_idf = idf.get(qt, 2.5)
        # First & rare words are stronger start anchors
        pos_weight = w_idf * (1.25 if k == 0 else 1.0)

        hits = exact_idx.get(qt)
        if hits:
            for pos in hits:
                if base_start <= pos < base_end:
                    est = pos - k
                    if base_start - 2 <= est < base_end:
                        votes[max(base_start, est)] += pos_weight
        elif (is_last and len(qt) >= 3) or len(qt) >= 4:
            # Prefix lookup for truncated last word or minor suffix typo
            p3 = qt[:3]
            phits = prefix3_idx.get(p3)
            if phits and len(phits) <= 180:
                for pos in phits:
                    if base_start <= pos < base_end:
                        tt = tokens[pos]
                        if (is_last and tt.startswith(qt)) or (not is_last and abs(len(tt) - len(qt)) <= 2):
                            est = pos - k
                            if base_start - 2 <= est < base_end:
                                votes[max(base_start, est)] += pos_weight * 0.85

    # Smooth nearby votes (bucket width ±1) to pick top seed peaks
    seed_scores: List[Tuple[float, int]] = []
    if votes:
        for est, sc in votes.items():
            agg = sc + 0.5 * votes.get(est - 1, 0.0) + 0.5 * votes.get(est + 1, 0.0)
            seed_scores.append((agg, est))
        seed_scores.sort(key=lambda x: x[0], reverse=True)

    # Collect unique refined positions around top vote seeds
    candidate_starts: List[int] = []
    seen_starts = set()

    def _add_seed_window(center: int, radius: int = 2) -> None:
        lo = max(base_start, center - radius)
        hi = min(base_end - 1, center + radius)
        for p in range(lo, hi + 1):
            if p not in seen_starts:
                seen_starts.add(p)
                candidate_starts.append(p)

    # Take up to 28 distinct vote peaks (spaced >= 2 tokens apart)
    picked_peaks = 0
    peak_centers: List[int] = []
    for _, est in seed_scores:
        if any(abs(est - pc) <= 2 for pc in peak_centers):
            continue
        peak_centers.append(est)
        _add_seed_window(est, radius=2)
        picked_peaks += 1
        if picked_peaks >= 28:
            break

    # Add local probe window around expected proportional position (helps short queries with typos)
    if expected_pos is not None:
        probe_lo = max(base_start, expected_pos - 28)
        probe_hi = min(base_end - 1, expected_pos + 28)
        for p in range(probe_lo, probe_hi + 1):
            if p not in seen_starts:
                seen_starts.add(p)
                candidate_starts.append(p)

    # Fallback: if query is very short or produced almost no votes, scan entire span lightly
    if len(candidate_starts) < 8 and (base_end - base_start) <= 1200:
        for p in range(base_start, base_end):
            if p not in seen_starts:
                seen_starts.add(p)
                candidate_starts.append(p)

    # Score all candidate starts
    scored: List[Tuple[int, int, float]] = []
    for st in candidate_starts:
        sc, en = _score_ordered_prefix_span(q_tokens, q_str, tokens, st, base_end)
        if sc >= min_cand_score:
            scored.append((st, en, sc))

    if not scored:
        return []

    # Non-maximum suppression: keep strongest local peak within radius = max(2, q_len // 2)
    scored.sort(key=lambda x: x[2], reverse=True)
    min_sep = max(2, q_len // 2)
    peaks: List[Tuple[int, int, float]] = []
    for st, en, sc in scored:
        if any(abs(st - ps) < min_sep for ps, _, _ in peaks):
            continue
        peaks.append((st, en, sc))
        if len(peaks) >= max_candidates:
            break

    peaks.sort(key=lambda x: x[0])
    return peaks


# ---------------------------------------------------------------------------
# Global Monotonic Dynamic Programming (Viterbi) Solver
# ---------------------------------------------------------------------------

def _solve_global_monotonic_dp(
    candidates_per_item: List[List[Tuple[int, int, float]]],
    avg_tokens_per_img: float,
    skip_threshold: float = 64.0,
) -> List[Optional[Tuple[int, int, float]]]:
    """
    Find the globally optimal monotonic sequence of matches across all numbered
    images with an explicit SKIP option for unspoken/missing sentences.

    Immune to cursor poisoning: a single missing or out-of-order clip cannot
    jump the pointer forward and ruin downstream clips, because skipping it
    yields vastly higher total global score across all remaining clips.
    """
    n = len(candidates_per_item)
    if n == 0:
        return []

    NEG_INF = -1e15
    # dp[i][k] = max total score over images 0..i given image i matches candidate k
    dp: List[List[float]] = []
    parent: List[List[Optional[Tuple[int, int]]]] = []

    # Track best overall prefix ending at any matched (i, k) for long skip recovery
    best_all_val = 0.0
    best_all_state: Optional[Tuple[int, int]] = None
    best_all_img_idx = -1

    # Also keep recent matched images for fast banded lookback
    MAX_LOOKBACK = 30

    for i in range(n):
        cands = candidates_per_item[i]
        cur_dp = [NEG_INF] * len(cands)
        cur_par: List[Optional[Tuple[int, int]]] = [None] * len(cands)

        for k, (cs, ce, cscore) in enumerate(cands):
            # Option 1: image i is the very first matched image (images 0..i-1 skipped)
            # Mild positional prior for very first match so duplicate near end isn't picked
            init_pen = 0.0
            if i == 0 and cs > max(40, int(avg_tokens_per_img * 4)):
                init_pen = min(14.0, 0.015 * cs)
            best_v = i * skip_threshold + cscore - init_pen
            best_p: Optional[Tuple[int, int]] = None

            # Option 2: transition from a previous matched image p < i
            p_start = max(0, i - MAX_LOOKBACK)
            for p in range(p_start, i):
                prev_cands = candidates_per_item[p]
                if not prev_cands:
                    continue
                prev_dp = dp[p]
                skipped_between = i - p - 1
                skip_bonus = skipped_between * skip_threshold
                # Expected token advance if clips p..i are roughly uniform
                expected_advance = (i - p) * max(4.0, avg_tokens_per_img)

                for pk, (ps, pe, _) in enumerate(prev_cands):
                    pv = prev_dp[pk]
                    if pv <= NEG_INF * 0.5:
                        continue

                    # Strict monotonic start order (no backward jumps)
                    if cs <= ps:
                        continue

                    # Transition penalty:
                    # 1. Overlap penalty if cur starts well before prev ends
                    if cs < pe - 1:
                        overlap_pen = 3.5 * (pe - 1 - cs)
                    else:
                        overlap_pen = 0.0

                    # 2. Gentle jump penalty for abnormally large forward gaps
                    # Note: 0..18 extra tokens after pe is normal when prev filename was truncated
                    gap_after_prev = cs - (pe + 1)
                    allowed_free_gap = max(20.0, expected_advance * 2.2)
                    if gap_after_prev > allowed_free_gap:
                        excess = gap_after_prev - allowed_free_gap
                        jump_pen = min(22.0, 0.035 * excess)
                    else:
                        jump_pen = 0.0

                    cand_v = pv + skip_bonus + cscore - overlap_pen - jump_pen
                    if cand_v > best_v:
                        best_v = cand_v
                        best_p = (p, pk)

            # Option 3: if > MAX_LOOKBACK consecutive skips happened, check global best anchor
            if best_all_state is not None and best_all_img_idx < p_start:
                bp, bpk = best_all_state
                ps, pe, _ = candidates_per_item[bp][bpk]
                if cs > ps:
                    skipped_between = i - bp - 1
                    gap_after_prev = max(0, cs - (pe + 1))
                    allowed_free = max(25.0, (i - bp) * max(4.0, avg_tokens_per_img) * 2.2)
                    jump_pen = min(22.0, 0.035 * max(0.0, gap_after_prev - allowed_free))
                    cand_v = dp[bp][bpk] + skipped_between * skip_threshold + cscore - jump_pen
                    if cand_v > best_v:
                        best_v = cand_v
                        best_p = (bp, bpk)

            cur_dp[k] = best_v
            cur_par[k] = best_p

        dp.append(cur_dp)
        parent.append(cur_par)

        # Update global best anchor tracker
        for k, v in enumerate(cur_dp):
            # Normalize by remaining skips comparison: compare v - i * skip_threshold
            norm_v = v - i * skip_threshold
            if norm_v > best_all_val:
                best_all_val = norm_v
                best_all_state = (i, k)
                best_all_img_idx = i

    # Pick globally optimal final state (allowing trailing images to be skipped)
    final_best_val = n * skip_threshold
    final_state: Optional[Tuple[int, int]] = None
    for i in range(n):
        trailing_skips = (n - 1 - i) * skip_threshold
        for k, v in enumerate(dp[i]):
            if v <= NEG_INF * 0.5:
                continue
            tot = v + trailing_skips
            if tot > final_best_val:
                final_best_val = tot
                final_state = (i, k)

    # Backtrack chosen matches
    result: List[Optional[Tuple[int, int, float]]] = [None] * n
    cur = final_state
    while cur is not None:
        ci, ck = cur
        result[ci] = candidates_per_item[ci][ck]
        cur = parent[ci][ck]

    return result


def _solve_unnumbered_global(
    candidates_per_item: List[List[Tuple[int, int, float]]],
    min_accept_score: float = 55.0,
) -> List[Optional[Tuple[int, int, float]]]:
    """
    Assign global best matches for unnumbered image datasets with span
    deduplication so two images don't collapse onto the exact same timestamp.
    """
    n = len(candidates_per_item)
    result: List[Optional[Tuple[int, int, float]]] = [None] * n

    # Sort images by their strongest candidate score descending
    order = sorted(
        range(n),
        key=lambda i: max((c[2] for c in candidates_per_item[i]), default=-1.0),
        reverse=True,
    )

    claimed_spans: List[Tuple[int, int]] = []

    def _overlap_ratio(s1: int, e1: int, s2: int, e2: int) -> float:
        inter = max(0, min(e1, e2) - max(s1, s2) + 1)
        if inter <= 0:
            return 0.0
        shorter = max(1, min(e1 - s1 + 1, e2 - s2 + 1))
        return inter / shorter

    for idx in order:
        cands = sorted(candidates_per_item[idx], key=lambda c: c[2], reverse=True)
        if not cands:
            continue

        chosen = None
        for st, en, sc in cands:
            if sc < min_accept_score:
                break
            if not any(_overlap_ratio(st, en, cs, ce) > 0.65 for cs, ce in claimed_spans):
                chosen = (st, en, sc)
                break

        if chosen is None and cands[0][2] >= min_accept_score:
            chosen = cands[0]

        if chosen is not None:
            result[idx] = chosen
            claimed_spans.append((chosen[0], chosen[1]))

    return result


# ---------------------------------------------------------------------------
# Gapless Anchor-Bounded Timeline Builder
# ---------------------------------------------------------------------------

def _build_contiguous_segment_clips(
    segment_items: List[Dict[str, Any]],
    seg_t_start: float,
    seg_t_end: float,
    transcript_words: List[Dict[str, Any]],
    start_clip_no: int = 1,
) -> List[Dict[str, Any]]:
    """
    Build a 100% gapless, anchor-bounded clip sequence covering [seg_t_start, seg_t_end].
    - Anchor clips (matched=True) lock strictly to their true narration start timestamps,
      so truncated filenames automatically extend through the full spoken sentence up to
      the next anchor's start time!
    - Unmatched/interpolated clips are placed cleanly inside the gap between surrounding
      anchors (borrowing modest tail duration from the preceding anchor only when the gap
      is narrower than min_interp_dur) without ever drifting downstream anchors.
    """
    n = len(segment_items)
    if n == 0:
        return []

    seg_t_start = round(max(0.0, seg_t_start), 3)
    seg_t_end = round(max(seg_t_start + 0.5, seg_t_end), 3)
    total_dur = seg_t_end - seg_t_start

    anchor_indices = [i for i, it in enumerate(segment_items) if it["matched"]]

    # Fallback if zero anchors matched in this segment: even split
    if not anchor_indices:
        step = total_dur / n
        out: List[Dict[str, Any]] = []
        for i, it in enumerate(segment_items):
            s = seg_t_start + i * step
            e = seg_t_end if i == n - 1 else seg_t_start + (i + 1) * step
            out.append({
                "no": start_clip_no + i,
                "filename": it["filename"],
                "text": it["raw_text"],
                "transcript_text": "",
                "start": round(s, 3),
                "end": round(e, 3),
                "duration": round(max(0.5, e - s), 3),
                "match_score": it["match_score"],
                "match_status": "fallback",
            })
        return out

    # Step 1: Compute strictly increasing start timestamps for every anchor
    min_anchor_dur = 0.65
    anchor_starts: Dict[int, float] = {}

    for pos_in_anc, idx in enumerate(anchor_indices):
        raw_s = float(segment_items[idx]["raw_start"])
        if pos_in_anc == 0 and idx == 0:
            raw_s = seg_t_start
        else:
            raw_s = max(seg_t_start, min(seg_t_end - 0.5, raw_s))
        anchor_starts[idx] = raw_s

    # Enforce strict monotonicity among anchor starts
    for pos_in_anc in range(1, len(anchor_indices)):
        prev_i = anchor_indices[pos_in_anc - 1]
        cur_i = anchor_indices[pos_in_anc]
        if anchor_starts[cur_i] < anchor_starts[prev_i] + min_anchor_dur:
            anchor_starts[cur_i] = min(seg_t_end - 0.3, anchor_starts[prev_i] + min_anchor_dur)

    # Step 2: Assign start times for ALL clips (anchors + interpolated runs)
    clip_starts: List[float] = [0.0] * n
    clip_starts[0] = seg_t_start

    # Leading unmatched clips before the first anchor (if first anchor > 0)
    first_anc = anchor_indices[0]
    if first_anc > 0:
        first_anc_t = anchor_starts[first_anc]
        if first_anc_t - seg_t_start < first_anc * 0.8:
            # Give leading unmatched clips a modest slice before first anchor
            budget = min(first_anc * 1.2, total_dur * 0.25)
            first_anc_t = max(first_anc_t, seg_t_start + budget)
            anchor_starts[first_anc] = first_anc_t
        step = (first_anc_t - seg_t_start) / first_anc
        for j in range(first_anc):
            clip_starts[j] = seg_t_start + j * step

    # Anchor-to-anchor intervals
    for pos_in_anc, cur_i in enumerate(anchor_indices):
        clip_starts[cur_i] = anchor_starts[cur_i] if cur_i > 0 else seg_t_start

        if pos_in_anc + 1 < len(anchor_indices):
            next_i = anchor_indices[pos_in_anc + 1]
            unmatched_between = next_i - cur_i - 1
            if unmatched_between > 0:
                cur_s = clip_starts[cur_i]
                next_s = anchor_starts[next_i]
                cur_raw_e = float(segment_items[cur_i]["raw_end"])
                span_total = max(0.3, next_s - cur_s)

                # Natural gap after cur anchor finishes speaking until next anchor starts
                natural_gap = max(0.0, next_s - cur_raw_e)
                min_interp = 0.85

                if natural_gap >= unmatched_between * min_interp:
                    # Plenty of silent/unmatched audio between anchors: place unmatched inside gap
                    interp_start = max(cur_s + min_anchor_dur, cur_raw_e)
                else:
                    # Narrow gap (e.g. 0.16s): keep >= 50% of cur anchor, borrow modest tail
                    needed = min(span_total * 0.48, unmatched_between * min_interp)
                    interp_start = max(cur_s + min(min_anchor_dur, span_total * 0.5), next_s - needed)

                interp_span = max(0.1, next_s - interp_start)
                step = interp_span / unmatched_between
                for offset in range(1, unmatched_between + 1):
                    clip_starts[cur_i + offset] = interp_start + (offset - 1) * step
        else:
            # Trailing unmatched clips after the last anchor
            trailing_unmatched = n - 1 - cur_i
            if trailing_unmatched > 0:
                cur_s = clip_starts[cur_i]
                cur_raw_e = float(segment_items[cur_i]["raw_end"])
                span_total = max(0.3, seg_t_end - cur_s)
                natural_gap = max(0.0, seg_t_end - cur_raw_e)
                min_interp = 0.85
                if natural_gap >= trailing_unmatched * min_interp:
                    interp_start = max(cur_s + min_anchor_dur, cur_raw_e)
                else:
                    needed = min(span_total * 0.48, trailing_unmatched * min_interp)
                    interp_start = max(cur_s + min(min_anchor_dur, span_total * 0.5), seg_t_end - needed)
                step = max(0.1, seg_t_end - interp_start) / trailing_unmatched
                for offset in range(1, trailing_unmatched + 1):
                    clip_starts[cur_i + offset] = interp_start + (offset - 1) * step

    # Step 3: Build final clip dicts with exact contiguous [start, end] & transcript slice
    # Pre-index word start times for fast transcript text extraction per clip
    w_starts = [float(w.get("start", 0.0)) for w in transcript_words]
    w_ptr = 0
    num_tw = len(transcript_words)

    processed: List[Dict[str, Any]] = []
    for i, it in enumerate(segment_items):
        s_t = round(clip_starts[i], 3)
        e_t = round(seg_t_end if i == n - 1 else clip_starts[i + 1], 3)
        if e_t <= s_t:
            e_t = round(min(seg_t_end, s_t + 0.25), 3)

        # Advance pointer to collect actual spoken transcript words in [s_t, e_t)
        while w_ptr < num_tw and w_starts[w_ptr] < s_t - 0.08:
            w_ptr += 1
        k = w_ptr
        spoken_parts: List[str] = []
        while k < num_tw and w_starts[k] < e_t - 0.04:
            spoken_parts.append(str(transcript_words[k].get("word", "")).strip())
            k += 1
        spoken_text = " ".join(p for p in spoken_parts if p).strip()

        processed.append({
            "no": start_clip_no + i,
            "filename": it["filename"],
            "text": it["raw_text"],
            "transcript_text": spoken_text,
            "start": s_t,
            "end": e_t,
            "duration": round(max(0.1, e_t - s_t), 3),
            "match_score": it["match_score"],
            "match_status": "matched" if it["matched"] else "interpolated",
        })

    return processed


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def align_images_to_transcript(
    image_filenames: List[str],
    transcript_words: List[Dict[str, Any]],
    total_audio_duration: float,
    bab_boundaries: Optional[List[Dict[str, Any]]] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Voiceover-First Smart Alignment v2 of image filenames to Whisper transcript.

    - Supports full & Windows-truncated filenames (mid-word or mid-sentence cuts).
    - Symmetrically normalizes Indonesian number words <-> digits.
    - Uses Global Monotonic DP (Viterbi) with explicit SKIP state for numbered
      datasets (100% immune to cursor poisoning and duplicate-phrase jumps).
    - Uses deduplicated global matching + chronological sorting for unnumbered
      datasets.
    - Guarantees 100% gapless, contiguous timeline coverage from 0.0s to
      total_audio_duration.
    """
    if not image_filenames:
        return []

    if progress_callback:
        progress_callback("Mempersiapkan indeks teks & normalisasi nama file...", 0.05)

    # 1. Parse & normalize all image filenames
    cleaned_items: List[Dict[str, Any]] = []
    for fname in image_filenames:
        seq, has_num, raw_text = clean_filename_to_text(fname)
        norm_text = normalize_text_for_matching(raw_text)
        q_tokens = norm_text.split()
        cleaned_items.append({
            "filename": fname,
            "seq": seq,
            "has_number": has_num,
            "raw_text": raw_text,
            "norm_text": norm_text,
            "q_tokens": q_tokens,
            "word_count": max(1, len(q_tokens)),
        })

    num_images = len(cleaned_items)
    num_words = len(transcript_words)

    # Edge case: No transcript words
    if num_words == 0:
        aligned: List[Dict[str, Any]] = []
        if bab_boundaries:
            for idx, item in enumerate(cleaned_items):
                b = _find_boundary_for_seq(item["seq"], bab_boundaries)
                if b and b.get("time_end", 0) > b.get("time_start", 0):
                    b_imgs = [it for it in cleaned_items if b["img_start"] <= it["seq"] <= b["img_end"]]
                    b_count = max(1, len(b_imgs))
                    pos_in_b = next((i for i, it in enumerate(b_imgs) if it["seq"] == item["seq"]), 0)
                    b_dur = b["time_end"] - b["time_start"]
                    step = b_dur / b_count
                    s = round(b["time_start"] + pos_in_b * step, 3)
                    e = round(b["time_end"] if pos_in_b == b_count - 1 else b["time_start"] + (pos_in_b + 1) * step, 3)
                else:
                    slice_dur = total_audio_duration / num_images if num_images > 0 else 5.0
                    s = round(idx * slice_dur, 3)
                    e = round(total_audio_duration if idx == num_images - 1 else (idx + 1) * slice_dur, 3)
                aligned.append({
                    "no": idx + 1,
                    "filename": item["filename"],
                    "text": item["raw_text"],
                    "transcript_text": "",
                    "start": s,
                    "end": e,
                    "duration": round(max(0.5, e - s), 3),
                    "match_score": 0.0,
                    "match_status": "fallback",
                })
        else:
            slice_dur = total_audio_duration / num_images if num_images > 0 else 5.0
            for i, item in enumerate(cleaned_items):
                s = round(i * slice_dur, 3)
                e = round(total_audio_duration if i == num_images - 1 else (i + 1) * slice_dur, 3)
                aligned.append({
                    "no": i + 1,
                    "filename": item["filename"],
                    "text": item["raw_text"],
                    "transcript_text": "",
                    "start": s,
                    "end": e,
                    "duration": round(max(0.5, e - s), 3),
                    "match_score": 0.0,
                    "match_status": "fallback",
                })
        if progress_callback:
            progress_callback(f"Selesai (tanpa transkrip): {len(aligned)} klip.", 1.0)
        return aligned

    # 2. Build canonical token stream & inverted index from Whisper words
    tokens, tok_orig_starts, tok_orig_ends = _tokenize_transcript_words(transcript_words)
    num_tokens = len(tokens)
    if num_tokens == 0:
        return align_images_to_transcript(image_filenames, [], total_audio_duration, bab_boundaries, progress_callback)

    exact_idx, prefix3_idx, idf = _build_token_index(tokens)

    # Pre-calculate token index spans for BAB boundaries if present
    bab_tok_spans: Dict[Any, Tuple[int, int]] = {}
    if bab_boundaries:
        for b in bab_boundaries:
            b_num = b.get("bab_num")
            t_s = float(b.get("time_start", 0.0))
            t_e = float(b.get("time_end", total_audio_duration))
            t_indices = [
                ti for ti in range(num_tokens)
                if (
                    transcript_words[tok_orig_starts[ti]].get("bab_num") == b_num
                    or (
                        transcript_words[tok_orig_starts[ti]].get("bab_num") is None
                        and t_s <= float(transcript_words[tok_orig_starts[ti]].get("start", 0.0)) <= t_e
                    )
                )
            ]
            if t_indices:
                bab_tok_spans[b_num] = (t_indices[0], t_indices[-1] + 1)

    # Detect numbered vs unnumbered dataset
    numbered_count = sum(1 for it in cleaned_items if it["has_number"])
    is_numbered_dataset = numbered_count >= num_images * 0.7

    if is_numbered_dataset:
        cleaned_items.sort(key=lambda it: (it["seq"], it["filename"].lower()))

    # 3. Gather Top-K prefix-aware candidates for every image
    candidates_per_item: List[List[Tuple[int, int, float]]] = []
    item_babs: List[Optional[Dict[str, Any]]] = []
    avg_tokens_per_img = max(4.0, num_tokens / max(1, num_images))

    report_every = max(1, num_images // 20)
    for idx, item in enumerate(cleaned_items):
        b_info = _find_boundary_for_seq(item["seq"], bab_boundaries)
        item_babs.append(b_info)
        if b_info and b_info.get("bab_num") in bab_tok_spans:
            base_start, base_end = bab_tok_spans[b_info["bab_num"]]
        else:
            base_start, base_end = 0, num_tokens

        expected_pos = None
        if is_numbered_dataset:
            expected_pos = base_start + int((idx / max(1, num_images)) * (base_end - base_start))

        cands = _find_candidates_for_query(
            q_tokens=item["q_tokens"],
            q_str=item["norm_text"],
            tokens=tokens,
            exact_idx=exact_idx,
            prefix3_idx=prefix3_idx,
            idf=idf,
            base_start=base_start,
            base_end=base_end,
            expected_pos=expected_pos,
            max_candidates=14,
            min_cand_score=46.0,
        )
        candidates_per_item.append(cands)

        if progress_callback and ((idx + 1) % report_every == 0 or idx == num_images - 1):
            pct = 0.10 + 0.65 * ((idx + 1) / num_images)
            progress_callback(f"Memindai kandidat klip {idx + 1}/{num_images}...", pct)

    # 4. Solve optimal global alignment
    if progress_callback:
        progress_callback("Mengoptimalkan jalur sinkronisasi global (Viterbi DP)...", 0.80)

    if is_numbered_dataset:
        # If multi-BAB, solve DP independently per BAB slice so boundaries stay crisp
        if bab_boundaries and bab_tok_spans:
            chosen: List[Optional[Tuple[int, int, float]]] = [None] * num_images
            by_bab: Dict[Any, List[int]] = defaultdict(list)
            for idx, b_info in enumerate(item_babs):
                key = b_info.get("bab_num") if b_info else None
                by_bab[key].append(idx)
            for b_key, idxs in by_bab.items():
                sub_cands = [candidates_per_item[i] for i in idxs]
                if b_key in bab_tok_spans:
                    b_s, b_e = bab_tok_spans[b_key]
                    sub_avg = max(4.0, (b_e - b_s) / max(1, len(idxs)))
                else:
                    sub_avg = avg_tokens_per_img
                sub_res = _solve_global_monotonic_dp(sub_cands, sub_avg, skip_threshold=64.0)
                for local_i, global_i in enumerate(idxs):
                    chosen[global_i] = sub_res[local_i]
        else:
            chosen = _solve_global_monotonic_dp(candidates_per_item, avg_tokens_per_img, skip_threshold=64.0)
    else:
        chosen = _solve_unnumbered_global(candidates_per_item, min_accept_score=55.0)

    # 5. Assemble matched metadata records
    matched_records: List[Dict[str, Any]] = []
    for idx, item in enumerate(cleaned_items):
        ch = chosen[idx]
        if ch is not None:
            st_tok, en_tok, sc = ch
            orig_s = tok_orig_starts[min(st_tok, num_tokens - 1)]
            orig_e = tok_orig_ends[min(en_tok, num_tokens - 1)]
            s_time = float(transcript_words[orig_s].get("start", 0.0))
            e_time = float(transcript_words[orig_e].get("end", s_time + 0.5))
            matched_records.append({
                "orig_idx": idx,
                "filename": item["filename"],
                "seq": item["seq"],
                "has_number": item["has_number"],
                "raw_text": item["raw_text"],
                "raw_start": s_time,
                "raw_end": e_time,
                "best_start_idx": orig_s,
                "best_end_idx": orig_e,
                "match_score": round(max(0.0, min(100.0, sc)), 1),
                "matched": True,
                "bab_info": item_babs[idx],
            })
        else:
            # Record honest best raw score (below skip threshold) for user transparency
            best_raw = max((c[2] for c in candidates_per_item[idx]), default=0.0)
            matched_records.append({
                "orig_idx": idx,
                "filename": item["filename"],
                "seq": item["seq"],
                "has_number": item["has_number"],
                "raw_text": item["raw_text"],
                "raw_start": 0.0,
                "raw_end": 0.0,
                "best_start_idx": -1,
                "best_end_idx": -1,
                "match_score": round(max(0.0, min(100.0, best_raw)), 1),
                "matched": False,
                "bab_info": item_babs[idx],
            })

    # Ordering
    if not is_numbered_dataset:
        # Put matched clips in exact narration order; append any unmatched at the end
        matched_only = [r for r in matched_records if r["matched"]]
        unmatched_only = [r for r in matched_records if not r["matched"]]
        matched_only.sort(key=lambda c: (c["raw_start"], c["best_start_idx"]))
        matched_records = matched_only + unmatched_only
    else:
        matched_records.sort(key=lambda c: (c["seq"], c["filename"].lower()))

    # 6. Build 100% contiguous, gapless anchor-bounded timeline
    if progress_callback:
        progress_callback("Menyusun timeline presisi bebas celah...", 0.92)

    processed_clips: List[Dict[str, Any]] = []
    if bab_boundaries:
        for b in bab_boundaries:
            b_num = b.get("bab_num")
            b_t_start = float(b.get("time_start", 0.0))
            b_t_end = float(b.get("time_end", total_audio_duration))
            b_clips = [c for c in matched_records if c.get("bab_info") and c["bab_info"].get("bab_num") == b_num]
            if not b_clips:
                continue
            built = _build_contiguous_segment_clips(
                b_clips,
                b_t_start,
                b_t_end,
                transcript_words,
                start_clip_no=len(processed_clips) + 1,
            )
            processed_clips.extend(built)

        # Include any clips not mapped to a BAB (defensive fallback)
        mapped_files = {c["filename"] for c in processed_clips}
        leftover = [c for c in matched_records if c["filename"] not in mapped_files]
        if leftover:
            tail_s = processed_clips[-1]["end"] if processed_clips else 0.0
            built = _build_contiguous_segment_clips(
                leftover,
                tail_s,
                max(tail_s + 1.0, total_audio_duration),
                transcript_words,
                start_clip_no=len(processed_clips) + 1,
            )
            processed_clips.extend(built)
    else:
        processed_clips = _build_contiguous_segment_clips(
            matched_records,
            0.0,
            total_audio_duration,
            transcript_words,
            start_clip_no=1,
        )

    # Strict final clamp: ensure last clip ends EXACTLY at total_audio_duration
    if processed_clips:
        processed_clips[-1]["end"] = round(total_audio_duration, 3)
        processed_clips[-1]["duration"] = round(
            max(0.1, processed_clips[-1]["end"] - processed_clips[-1]["start"]), 3
        )

    if progress_callback:
        matched_n = sum(1 for c in processed_clips if c.get("match_status") == "matched")
        avg_sc = sum(c.get("match_score", 0.0) for c in processed_clips) / max(1, len(processed_clips))
        progress_callback(
            f"Sinkronisasi selesai · {matched_n}/{len(processed_clips)} klip terkunci (rata-rata {avg_sc:.1f}%)",
            1.0,
        )

    return processed_clips
