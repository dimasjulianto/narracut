"""
Comprehensive Unit & Regression Tests for NarraCut Smart Alignment Engine v2,
Strict Cache / Timeline Hash Validation, Adaptive SRT, and LiveProgressTracker v2.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from engine.aligner import (
    align_images_to_transcript,
    clean_filename_to_text,
    normalize_text_for_matching,
)
from engine.project_store import compute_timeline_hash
from engine.renderer import can_reuse_polos_video
from engine.transcriber import (
    _is_transcript_cache_valid,
    generate_adaptive_capcut_srt_from_words,
)


def _make_words(sentence: str, start_t: float = 0.0, step: float = 0.35):
    words = []
    t = start_t
    for tok in sentence.split():
        words.append({"word": tok, "start": round(t, 3), "end": round(t + step * 0.85, 3), "probability": 0.99})
        t += step
    return words, round(t, 3)


class TestSmartAlignerV2(unittest.TestCase):
    def test_indonesian_number_normalization(self):
        self.assertEqual(
            normalize_text_for_matching("Dua puluh November tahun seribu sembilan ratus lima puluh tiga"),
            "20 november tahun 1953",
        )
        self.assertEqual(
            normalize_text_for_matching("20 November tahun 1953"),
            "20 november tahun 1953",
        )
        self.assertEqual(
            normalize_text_for_matching("Sepuluh ribu tentara dan seratus tujuh puluh empat meriam"),
            "10000 tentara dan 174 meriam",
        )
        self.assertEqual(
            normalize_text_for_matching("10.000 tentara dan 174 meriam"),
            "10000 tentara dan 174 meriam",
        )

    def test_truncated_and_full_filenames_user_example(self):
        """Exact user scenario: Scene 1 truncated mid-word ('ke tim'), Scene 2 full with '..jpg'."""
        s1 = "Kaligawe, nama yang selalu muncul saat orang berbicara tentang perjalanan ke timur Semarang."
        s2 = "Kawasan ini berada di Genuk, di antara kota, jalur timur, dan pesisir Panturah."
        s3 = "Di atas aliran sungai itu berdiri sebuah jembatan."

        w1, t1 = _make_words(s1, 0.0, 0.40)
        w2, t2 = _make_words(s2, t1 + 0.2, 0.40)
        w3, t3 = _make_words(s3, t2 + 0.2, 0.40)
        all_words = w1 + w2 + w3

        imgs = [
            "01 Kaligawe. Nama yang selalu muncul saat orang berbicara tentang perjalanan ke tim.jpg",
            "02 Kawasan ini berada di Genuk, di antara kota, jalur timur, dan pesisir Pantura..jpg",
            "03 Di atas aliran sungai itu berdiri sebuah jembatan..jpg",
        ]

        progress_events = []
        clips = align_images_to_transcript(
            imgs, all_words, total_audio_duration=t3,
            progress_callback=lambda m, p: progress_events.append((m, p)),
        )

        self.assertEqual(len(clips), 3)
        self.assertGreaterEqual(len(progress_events), 3)
        self.assertEqual(progress_events[-1][1], 1.0)

        # Scene 1 truncated filename must score >= 95% AND extend all the way to Scene 2 start!
        self.assertGreaterEqual(clips[0]["match_score"], 95.0)
        self.assertEqual(clips[0]["match_status"], "matched")
        self.assertAlmostEqual(clips[0]["start"], 0.0, places=2)
        self.assertAlmostEqual(clips[0]["end"], w2[0]["start"], places=2)
        self.assertIn("Semarang", clips[0]["transcript_text"])

        # Scene 2 with double dot + Whisper typo ('Panturah') must score >= 95%
        self.assertGreaterEqual(clips[1]["match_score"], 95.0)
        self.assertAlmostEqual(clips[1]["start"], w2[0]["start"], places=2)
        self.assertAlmostEqual(clips[1]["end"], w3[0]["start"], places=2)

        # Scene 3 ends at exact total duration
        self.assertGreaterEqual(clips[2]["match_score"], 95.0)
        self.assertAlmostEqual(clips[2]["end"], t3, places=2)

    def test_anti_cursor_poisoning_with_unspoken_clips(self):
        """Missing/unspoken clips in the middle must NEVER poison downstream clips."""
        spoken_sentences = [
            "Kaligawe berada di pesisir utara kota Semarang.",
            "Setiap pagi ribuan kendaraan melintasi jembatan ini.",
            # Clip 3 & 4 intentionally NOT spoken in audio!
            "Tanahnya rata nyaris tanpa kemiringan sedikit pun.",
            "Air dari hulu dan laut bertemu di muara.",
            "Banjir rob datang saat hujan turun bersamaan.",
            "Warga sekitar telah belajar menyesuaikan diri.",
        ]
        all_words = []
        t = 0.0
        starts = []
        for s in spoken_sentences:
            starts.append(t)
            w, t = _make_words(s, t, 0.38)
            all_words.extend(w)
            t += 0.25

        imgs = [
            "01 Kaligawe berada di pesisir utara kota Semarang.jpg",
            "02 Setiap pagi ribuan kendaraan melintasi jembatan ini.jpg",
            "03 Masalahnya bukan hanya kepadatan lalu lintas.jpg",  # unspoken
            "04 Kawasan ini berada di dataran rendah dekat pantai.jpg",  # unspoken
            "05 Tanahnya rata nyaris tanpa kemiringan sedikit pun.jpg",
            "06 Air dari hulu dan laut bertemu di muara.jpg",
            "07 Banjir rob datang saat hujan turun bersamaan.jpg",
            "08 Warga sekitar telah belajar menyesuaikan diri.jpg",
        ]

        clips = align_images_to_transcript(imgs, all_words, total_audio_duration=t)
        self.assertEqual(len(clips), 8)

        # Spoken clips (0, 1, 4, 5, 6, 7) must all be locked at >= 95%
        for i in (0, 1, 4, 5, 6, 7):
            self.assertEqual(clips[i]["match_status"], "matched", f"Clip #{i+1} should be matched")
            self.assertGreaterEqual(clips[i]["match_score"], 95.0)

        # Unspoken clips (2, 3) must be cleanly interpolated without shifting clip #5!
        self.assertEqual(clips[2]["match_status"], "interpolated")
        self.assertEqual(clips[3]["match_status"], "interpolated")
        self.assertAlmostEqual(clips[4]["start"], starts[2], places=2)
        self.assertAlmostEqual(clips[5]["start"], starts[3], places=2)

        # Strict gapless contiguity check
        self.assertAlmostEqual(clips[0]["start"], 0.0, places=3)
        for i in range(len(clips) - 1):
            self.assertAlmostEqual(clips[i]["end"], clips[i + 1]["start"], places=3)
        self.assertAlmostEqual(clips[-1]["end"], t, places=3)

    def test_duplicate_phrase_disambiguation(self):
        """Repeated sentences in script should map to their monotonic occurrences."""
        sents = [
            "Kota pelabuhan mulai tumbuh pesat di utara.",
            "Namun sungai tetap ada menandai batas kawasan ini.",
            "Gudang lama berdiri di sepanjang jalur distribusi.",
            "Namun sungai tetap ada menandai batas kawasan ini.",
            "Malam hari lampu jalan menyala sepanjang jembatan.",
        ]
        all_words = []
        t = 0.0
        starts = []
        for s in sents:
            starts.append(t)
            w, t = _make_words(s, t, 0.35)
            all_words.extend(w)
            t += 0.2

        imgs = [f"{i+1:02d} {s}.jpg" for i, s in enumerate(sents)]
        clips = align_images_to_transcript(imgs, all_words, total_audio_duration=t)
        for i, c in enumerate(clips):
            self.assertGreaterEqual(c["match_score"], 95.0)
            self.assertAlmostEqual(c["start"], starts[i], places=2)

    def test_unnumbered_out_of_order_recovery(self):
        sents = [
            "Pasukan bergerak cepat menuju lembah di utara.",
            "Jenderal memerintahkan barisan artileri bersiap.",
            "Hujan deras membasahi tanah sepanjang malam.",
        ]
        all_words = []
        t = 0.0
        for s in sents:
            w, t = _make_words(s, t, 0.35)
            all_words.extend(w)
            t += 0.2

        # Intentionally scrambled filenames with NO number prefix
        imgs = [
            "Hujan deras membasahi tanah sepanjang mal.jpg",
            "Pasukan bergerak cepat menuju lembah di utara.jpg",
            "Jenderal memerintahkan barisan artileri bersiap.jpg",
        ]
        clips = align_images_to_transcript(imgs, all_words, total_audio_duration=t)
        self.assertTrue(clips[0]["filename"].startswith("Pasukan"))
        self.assertTrue(clips[1]["filename"].startswith("Jenderal"))
        self.assertTrue(clips[2]["filename"].startswith("Hujan"))
        for c in clips:
            self.assertGreaterEqual(c["match_score"], 95.0)


class TestCacheAndTimelineHash(unittest.TestCase):
    def test_timeline_hash_and_polos_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            vo = os.path.join(tmp, "vo.wav")
            with open(vo, "wb") as f:
                f.write(b"RIFF12345")

            clips_a = [{"filename": "01 a.jpg", "start": 0.0, "end": 4.0, "motion": "Zoom", "transition": "fade"}]
            clips_b = [{"filename": "01 a.jpg", "start": 0.0, "end": 5.0, "motion": "Zoom", "transition": "fade"}]

            h_a = compute_timeline_hash(clips_a, vo)
            h_b = compute_timeline_hash(clips_b, vo)
            self.assertNotEqual(h_a, h_b)

            polos = os.path.join(tmp, "TEST_polos.mp4")
            with open(polos, "wb") as f:
                f.write(b"fake_mp4")
            meta = os.path.join(tmp, "TEST_render_meta.json")
            with open(meta, "w", encoding="utf-8") as f:
                json.dump({"target_w": 1920, "target_h": 1080, "timeline_hash": h_a}, f)

            self.assertTrue(can_reuse_polos_video(polos, 1920, 1080, h_a))
            self.assertFalse(can_reuse_polos_video(polos, 1920, 1080, h_b))
            self.assertFalse(can_reuse_polos_video(polos, 1080, 1920, h_a))

    def test_strict_transcript_cache_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            vo1 = os.path.join(tmp, "a.wav")
            vo2 = os.path.join(tmp, "b.wav")
            with open(vo1, "wb") as f:
                f.write(b"11111111")
            with open(vo2, "wb") as f:
                f.write(b"222222222222")

            st1 = os.stat(vo1)
            cache = {
                "audio_file": os.path.abspath(vo1),
                "audio_size": st1.st_size,
                "audio_mtime": round(st1.st_mtime, 2),
                "requested_language": "id",
                "words": [{"word": "halo", "start": 0.0, "end": 0.5}],
            }
            self.assertTrue(_is_transcript_cache_valid(cache, vo1, "id"))
            # Different audio file must NOT reuse cache!
            self.assertFalse(_is_transcript_cache_valid(cache, vo2, "id"))
            # Different language must NOT reuse cache!
            self.assertFalse(_is_transcript_cache_valid(cache, vo1, "en"))
            # Modified file size must NOT reuse cache!
            with open(vo1, "wb") as f:
                f.write(b"11111111999999")
            self.assertFalse(_is_transcript_cache_valid(cache, vo1, "id"))

    def test_adaptive_srt_generation(self):
        words, dur = _make_words("Kaligawe ternyata sangat ramai pada jam sibuk.", 0.0, 0.35)
        with tempfile.TemporaryDirectory() as tmp:
            out_srt = os.path.join(tmp, "test_adaptive.srt")
            saved = generate_adaptive_capcut_srt_from_words(words, dur, out_srt)
            self.assertEqual(saved, out_srt)
            self.assertTrue(os.path.exists(out_srt))
            with open(out_srt, "r", encoding="utf-8-sig") as f:
                content = f.read()
            self.assertIn("-->", content)
            self.assertIn("ternyata", content)


class TestLiveProgressTrackerV2(unittest.TestCase):
    def test_monotonic_guard_html_escape_and_fail_state(self):
        from ui.components import LiveProgressTracker

        rendered_html = []
        fake_ph = MagicMock()
        fake_ph.markdown.side_effect = lambda h, **kw: rendered_html.append(h)

        with patch("ui.components.st.empty", return_value=fake_ph):
            tr = LiveProgressTracker(
                "Auto-Pilot · <DEMO-PROJECT>",
                stages=["Audio", "Whisper", "Render"],
                min_render_interval=0.0,
            )
            tr.update("Step 1 <script>alert(1)</script>", 0.40, stage=1, force=True)
            # Attempt backward jump (e.g. NVENC fallback) -> must stay >= 0.40!
            tr.update("Fallback encoder", 0.10, force=True)
            self.assertGreaterEqual(tr._last_pct, 0.40)

            # HTML must be escaped
            self.assertNotIn("<script>", rendered_html[-2])
            self.assertIn("&lt;script&gt;", rendered_html[-2])

            # Fail state preserves error visibly instead of clearing
            tr.fail("FFmpeg exit 1")
            self.assertTrue(tr._failed)
            self.assertIn("a-prog-err", rendered_html[-1])
            self.assertIn("FFmpeg exit 1", rendered_html[-1])


class TestCrossPlatformHelpers(unittest.TestCase):
    def test_capcut_default_draft_root_platform_paths(self):
        from engine.capcut_exporter import get_default_capcut_draft_root

        with patch("engine.capcut_exporter.sys.platform", "darwin"):
            mac_path = get_default_capcut_draft_root()
            self.assertTrue(mac_path.endswith("Movies/CapCut/User Data/Projects/com.lveditor.draft"))

        with patch("engine.capcut_exporter.sys.platform", "win32"):
            win_path = get_default_capcut_draft_root()
            self.assertTrue(win_path.endswith(r"CapCut\User Data\Projects\com.lveditor.draft"))


if __name__ == "__main__":
    unittest.main()
