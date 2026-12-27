"""Comprehensive tests for sound_design, procedural score starter tracks, picker fallback, and sections drop/vibe scoring."""

import math
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from studio import picker, score, sections, sound_design


class SoundDesignSynthesizerTests(unittest.TestCase):
    def test_synth_riser_all_styles_and_rising_profile(self):
        sr = 48000
        dur = 1.6
        expected_n = round(dur * sr)
        for style in ("cinematic", "dark_aura", "hard_phonk", "velocity_flow"):
            with self.subTest(style=style):
                x = sound_design.synth_riser(dur, sr=sr, style=style, rng=42)
                self.assertEqual(x.shape, (expected_n, 2))
                self.assertEqual(x.dtype, np.float32)
                self.assertTrue(np.isfinite(x).all())
                self.assertLessEqual(float(np.abs(x).max()), 0.95)
                # Energy must build cleanly from first half to second half
                rms_first = float(np.sqrt(np.mean(x[:expected_n // 2] ** 2)))
                rms_second = float(np.sqrt(np.mean(x[expected_n // 2:] ** 2)))
                self.assertGreater(rms_second, rms_first * 2.2)

    def test_synth_bass_impact_sub_weight_and_punch(self):
        sr = 48000
        soft = sound_design.synth_bass_impact(0.65, sr=sr, punch=0.5, rng=7)
        hard = sound_design.synth_bass_impact(0.65, sr=sr, punch=1.5, rng=7)
        self.assertEqual(soft.shape, (round(0.65 * sr), 2))
        self.assertEqual(hard.shape, (round(0.65 * sr), 2))
        self.assertTrue(np.isfinite(soft).all() and np.isfinite(hard).all())
        # Verify genuine sub-bass energy (<120 Hz) dominates spectrum
        mono = hard.mean(axis=1).astype(np.float64)
        spec = np.abs(np.fft.rfft(mono)) ** 2
        freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
        sub_ratio = float(spec[freqs <= 120.0].sum() / (spec.sum() + 1e-12))
        self.assertGreater(sub_ratio, 0.55)
        # Higher punch increases peak/early transient punch
        self.assertGreater(float(np.abs(hard[:sr // 20]).max()), float(np.abs(soft[:sr // 20]).max()))

    def test_synth_whip_whoosh_directional_stereo_panning(self):
        sr = 48000
        left = sound_design.synth_whip_whoosh(0.22, sr=sr, pan=-0.8, rng=11)
        right = sound_design.synth_whip_whoosh(0.22, sr=sr, pan=0.8, rng=11)
        center = sound_design.synth_whip_whoosh(0.22, sr=sr, pan=0.0, rng=11)
        for arr in (left, right, center):
            self.assertEqual(arr.shape, (round(0.22 * sr), 2))
            self.assertEqual(arr.dtype, np.float32)
            self.assertTrue(np.isfinite(arr).all())
        # pan < 0 -> Left clearly louder than Right; pan > 0 -> Right clearly louder than Left
        l_e_l, l_e_r = float(np.mean(left[:, 0] ** 2)), float(np.mean(left[:, 1] ** 2))
        r_e_l, r_e_r = float(np.mean(right[:, 0] ** 2)), float(np.mean(right[:, 1] ** 2))
        c_e_l, c_e_r = float(np.mean(center[:, 0] ** 2)), float(np.mean(center[:, 1] ** 2))
        self.assertGreater(l_e_l, l_e_r * 3.0)
        self.assertGreater(r_e_r, r_e_l * 3.0)
        self.assertAlmostEqual(c_e_l / (c_e_r + 1e-12), 1.0, delta=0.35)

    def test_synth_hit_brightness_spectral_balance(self):
        sr = 48000
        dark = sound_design.synth_hit(0.18, sr=sr, brightness=0.1, rng=5)
        bright = sound_design.synth_hit(0.18, sr=sr, brightness=0.95, rng=5)
        self.assertEqual(dark.shape, (round(0.18 * sr), 2))
        self.assertEqual(bright.shape, (round(0.18 * sr), 2))

        def centroid(x):
            mono = x.mean(axis=1).astype(np.float64)
            mag = np.abs(np.fft.rfft(mono))
            f = np.fft.rfftfreq(len(mono), 1.0 / sr)
            return float((f * mag).sum() / (mag.sum() + 1e-12))

        self.assertGreater(centroid(bright), centroid(dark) * 1.5)


class SoundDesignPlacementTests(unittest.TestCase):
    def test_design_sfx_respects_no_sfx_and_original_flags(self):
        plan = [
            dict(t0=0.0, dur=2.0, phase="build"),
            dict(t0=2.0, dur=1.5, phase="drop", is_drop=True, tin="whip_left"),
            dict(t0=3.5, dur=1.5, phase="climax", tin="zoom", sfx="hit"),
        ]
        for kwargs in (dict(no_sfx=True), dict(original=True), dict(intensity=0.0)):
            with self.subTest(**kwargs):
                sfx = sound_design.design_sfx_track(plan, 5.0, drop_t=2.0, **kwargs)
                self.assertEqual(sfx.shape, (5 * 48000, 2))
                self.assertFalse(np.any(sfx))

    def test_design_sfx_places_riser_impact_whoosh_and_ducks_speech(self):
        sr = 48000
        plan = [
            dict(t0=0.0, dur=2.5, phase="build"),
            dict(t0=2.5, dur=1.2, phase="drop", is_drop=True),
            dict(t0=3.7, dur=1.1, tin="whip", transition_dir="right"),
            dict(t0=4.8, dur=1.2, tin="whip", transition_dir="left", impact_strength=0.7),
            dict(t0=6.0, dur=2.0, dialogue=True, tin="zoom", sfx="hit"),
        ]
        sfx = sound_design.design_sfx_track(plan, 8.0, sr=sr, style="hard_phonk", drop_t=2.5, seed=3)
        self.assertEqual(sfx.shape, (8 * sr, 2))
        self.assertTrue(np.isfinite(sfx).all())
        self.assertLessEqual(float(np.abs(sfx).max()), 0.901)

        # Riser active before drop (1.0s..2.45s) and bass impact slams right at drop (2.5s..2.9s)
        pre_drop_rms = float(np.sqrt(np.mean(sfx[int(1.2 * sr):int(2.45 * sr)] ** 2)))
        at_drop_rms = float(np.sqrt(np.mean(sfx[int(2.5 * sr):int(2.85 * sr)] ** 2)))
        self.assertGreater(pre_drop_rms, 0.01)
        self.assertGreater(at_drop_rms, pre_drop_rms * 1.3)

        # Directional whip right around 3.7s -> right channel louder than left
        whip_r = sfx[int(3.55 * sr):int(3.82 * sr)]
        self.assertGreater(float(np.mean(whip_r[:, 1] ** 2)), float(np.mean(whip_r[:, 0] ** 2)) * 2.0)

        # Compare dialogue window ducking vs same timeline without dialogue flag
        plan_no_dlg = [dict(p, dialogue=False) for p in plan]
        sfx_unducked = sound_design.design_sfx_track(plan_no_dlg, 8.0, sr=sr, style="hard_phonk", drop_t=2.5, seed=3)
        dlg_rms_ducked = float(np.sqrt(np.mean(sfx[int(6.0 * sr):int(6.4 * sr)] ** 2)))
        dlg_rms_unducked = float(np.sqrt(np.mean(sfx_unducked[int(6.0 * sr):int(6.4 * sr)] ** 2)))
        self.assertGreater(dlg_rms_unducked, 0.005)
        self.assertLess(dlg_rms_ducked, dlg_rms_unducked * 0.45)


class MasteringTests(unittest.TestCase):
    def _test_program(self, dur_s=6.0, sr=48000, amp=0.15):
        t = np.arange(int(round(dur_s * sr)), dtype=np.float64) / sr
        sig = (
            0.50 * np.sin(2.0 * math.pi * 65.0 * t)
            + 0.30 * np.sin(2.0 * math.pi * 220.0 * t)
            + 0.20 * np.sin(2.0 * math.pi * 880.0 * t)
        ) * amp
        return np.stack([sig, sig * 0.95], axis=1).astype(np.float32)

    def test_master_audio_targets_minus14_lufs_and_true_peak_ceiling(self):
        sr = 48000
        for amp in (0.04, 0.25, 1.8):
            with self.subTest(amp=amp):
                raw = self._test_program(dur_s=5.0, sr=sr, amp=amp)
                mastered = sound_design.master_audio(raw, sr=sr, target_lufs=-14.0, true_peak_db=-1.0)
                self.assertEqual(mastered.shape, raw.shape)
                self.assertEqual(mastered.dtype, np.float32)
                self.assertTrue(np.isfinite(mastered).all())
                lufs = sound_design.measure_lufs(mastered, sr=sr)
                tp = sound_design.measure_true_peak_db(mastered)
                self.assertAlmostEqual(lufs, -14.0, delta=0.6)
                self.assertLessEqual(tp, -0.95)
                self.assertLessEqual(float(np.abs(mastered).max()), 10.0 ** (-1.0 / 20.0) + 1e-4)

    def test_master_audio_highpass_removes_subsonic_rumble(self):
        sr = 48000
        t = np.arange(4 * sr, dtype=np.float64) / sr
        rumble = 0.6 * np.sin(2.0 * math.pi * 10.0 * t)
        bass = 0.3 * np.sin(2.0 * math.pi * 80.0 * t)
        x = np.stack([rumble + bass, rumble + bass], axis=1).astype(np.float32)
        y = sound_design.master_audio(x, sr=sr, highpass_hz=30.0)
        spec_in = np.abs(np.fft.rfft(x[:, 0]))
        spec_out = np.abs(np.fft.rfft(y[:, 0]))
        freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
        i10 = int(np.argmin(np.abs(freqs - 10.0)))
        i80 = int(np.argmin(np.abs(freqs - 80.0)))
        ratio_in = float(spec_in[i10] / (spec_in[i80] + 1e-9))
        ratio_out = float(spec_out[i10] / (spec_out[i80] + 1e-9))
        self.assertLess(ratio_out, ratio_in * 0.18)

    def test_master_audio_smooth_dialogue_ducking(self):
        sr = 48000
        music = self._test_program(dur_s=6.0, sr=sr, amp=0.25)
        # Window-based ducking on [2.0s, 4.0s]
        ducked = sound_design.master_audio(music, sr=sr, speech_windows=[(2.0, 4.0)], duck_db=-10.0)
        rms_before = float(np.sqrt(np.mean(ducked[int(0.4 * sr):int(1.6 * sr)] ** 2)))
        rms_during = float(np.sqrt(np.mean(ducked[int(2.4 * sr):int(3.6 * sr)] ** 2)))
        rms_after = float(np.sqrt(np.mean(ducked[int(4.6 * sr):int(5.6 * sr)] ** 2)))
        self.assertLess(rms_during, rms_before * 0.55)
        self.assertLess(rms_during, rms_after * 0.55)

        # Voice-array sidechain ducking
        voice = np.zeros_like(music)
        t_v = np.arange(2 * sr, dtype=np.float64) / sr
        v_wave = (0.25 * np.sin(2.0 * math.pi * 310.0 * t_v)).astype(np.float32)
        voice[2 * sr:4 * sr, 0] = v_wave
        voice[2 * sr:4 * sr, 1] = v_wave
        env = sound_design.compute_ducking_envelope(voice, len(music), sr=sr, duck_db=-9.0)
        self.assertGreater(float(env[sr]), 0.95)
        self.assertLess(float(env[3 * sr]), 0.45)
        self.assertGreater(float(env[5 * sr]), 0.90)

    def test_master_audio_preserves_silence_and_sanitizes_nonfinite(self):
        zeros = np.zeros((48000 * 2, 2), dtype=np.float32)
        out = sound_design.master_audio(zeros, sr=48000)
        self.assertFalse(np.any(out))

        corrupt = self._test_program(dur_s=2.0, sr=48000, amp=0.2)
        corrupt[100, 0] = np.nan
        corrupt[200, 1] = np.inf
        clean = sound_design.master_audio(corrupt, sr=48000)
        self.assertTrue(np.isfinite(clean).all())
        self.assertLessEqual(sound_design.measure_true_peak_db(clean), -0.95)

    def test_master_audio_preserves_score_verify_alignment(self):
        track = score.generate_starter_track("velocity_flow", duration_s=8.0, seed=1)
        ref = track["audio"]
        mastered = sound_design.master_audio(ref, sr=48000, target_lufs=-14.0, true_peak_db=-1.0)
        ver = score.verify(ref, mastered, sr=48000, exact=True)
        self.assertTrue(ver["verified"], ver)
        self.assertTrue(all(abs(d) <= 4 for d in ver["delay_samples"]), ver)

    def test_measure_lufs_matches_ffmpeg_ebur128(self):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("ffmpeg not installed")
        track = score.generate_starter_track("hard_phonk", duration_s=8.0, seed=2)
        audio = track["audio"]
        our_lufs = sound_design.measure_lufs(audio, sr=48000)
        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "probe.wav"
            import wave
            pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype("<i2")
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(48000)
                wf.writeframes(pcm16.tobytes())
            res = subprocess.run(
                [ffmpeg, "-nostdin", "-i", str(wav_path), "-af", "ebur128=peak=true", "-f", "null", "-"],
                capture_output=True, text=True, check=True,
            )
            import re
            matches = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", res.stderr)
            self.assertTrue(matches, res.stderr[-400:])
            ff_lufs = float(matches[-1])
            self.assertAlmostEqual(our_lufs, ff_lufs, delta=0.8)
            self.assertAlmostEqual(ff_lufs, -14.0, delta=1.0)


class StarterTrackScoreTests(unittest.TestCase):
    def test_all_four_starter_styles_generate_mastered_beat_accurate_tracks(self):
        for style in score.STARTER_STYLES:
            with self.subTest(style=style):
                mus = score.generate_starter_track(style, duration_s=12.0, seed=4)
                audio = mus["audio"]
                self.assertEqual(audio.shape, (12 * 48000, 2))
                self.assertEqual(audio.dtype, np.float32)
                self.assertTrue(np.isfinite(audio).all())
                self.assertEqual(mus["style"], style)
                self.assertTrue(mus["generated"])
                # Broadcast loudness & ceiling
                lufs = sound_design.measure_lufs(audio, sr=48000)
                tp = sound_design.measure_true_peak_db(audio)
                self.assertAlmostEqual(lufs, -14.0, delta=0.8)
                self.assertLessEqual(tp, -0.95)
                # Ground-truth rhythm & drop metadata
                self.assertGreaterEqual(len(mus["beats_abs"]), 12)
                self.assertGreaterEqual(len(mus["downbeats_abs"]), 3)
                self.assertGreaterEqual(len(mus["phrases_abs"]), 2)
                self.assertTrue(1.5 <= mus["drop_abs"] <= 5.5, mus["drop_abs"])
                self.assertTrue(picker.audible_excerpt(mus, 0.0, 12.0))
                self.assertTrue(picker.measured_beat_support(mus, 0.0, 12.0))
                # Genuine buildup -> drop contrast inside the track
                drop_s = mus["drop_abs"]
                pre_rms = float(np.sqrt(np.mean(audio[int(0.2 * 48000):int((drop_s - 0.1) * 48000)] ** 2)))
                post_rms = float(np.sqrt(np.mean(audio[int(drop_s * 48000):int((drop_s + 3.0) * 48000)] ** 2)))
                self.assertGreater(post_rms, pre_rms * 1.45, f"{style}: pre={pre_rms:.4f}, post={post_rms:.4f}")
                # Compatible with existing score.excerpt and score.verify
                ref, meta = score.excerpt(mus, 12.0, dict(title=style, source=picker.STARTER_FALLBACK_LABEL))
                self.assertEqual(ref.shape, audio.shape)
                self.assertEqual(meta["samples"], len(audio))
                self.assertTrue(score.verify(ref, audio, exact=True)["verified"])

    def test_starter_track_determinism_and_aliases(self):
        a = score.generate_starter_track("sports_hype", duration_s=6.0, seed=99)
        b = score.generate_starter_track("hard_phonk", duration_s=6.0, seed=99)
        c = score.generate_starter_track("hard_phonk", duration_s=6.0, seed=100)
        self.assertEqual(a["style"], "hard_phonk")
        np.testing.assert_array_equal(a["audio"], b["audio"])
        self.assertFalse(np.array_equal(a["audio"], c["audio"]))
        self.assertEqual(score.normalize_starter_style("automotive_ramp"), "dark_aura")
        self.assertEqual(score.normalize_starter_style("sad piano"), "cinematic_emotional")
        self.assertEqual(score.normalize_starter_style("velocity"), "velocity_flow")


class PickerStarterFallbackTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, EDITOR_DATA=str(self.home), EDITOR_NO_STARTER_BEAT=""))

    def test_pick_still_returns_none_on_empty_library(self):
        empty = self.home / "music-library"
        empty.mkdir()
        with patch.dict(os.environ, EDITOR_MUSIC_LIBRARY=str(empty)):
            res = picker.pick(self.home, self.home, "football phonk", 0.8, None, [], 8.0, [], False,
                              lambda *a: None, lambda *a: (1.0, dict(start=0.0, why="x")), None, lambda *_: None, 1)
        self.assertEqual(res, (None, None))

    def test_resolve_automatic_soundtrack_uses_starter_on_empty_library_and_labels_clearly(self):
        empty = self.home / "music-library"
        empty.mkdir()
        msgs = []
        self.assertTrue(picker.starter_fallback_available())
        with patch.dict(os.environ, EDITOR_MUSIC_LIBRARY=str(empty)):
            mus, sound = picker.resolve_automatic_soundtrack(
                self.home, self.home, "football hype edit", 0.85, None, [], 8.0, [], False,
                lambda *a: None, lambda *a: (1.0, dict(start=0.0, why="x")), None, msgs.append, 5,
                category="football",
            )
        self.assertIsNotNone(mus)
        self.assertIsNotNone(sound)
        self.assertEqual(sound["source"], "generated starter beat — add MP3s to music-library for your own songs")
        self.assertEqual(sound["style"], "hard_phonk")
        self.assertTrue(sound["generated"])
        self.assertTrue(any("add MP3s to music-library" in m for m in msgs))
        self.assertAlmostEqual(sound_design.measure_lufs(mus["audio"]), -14.0, delta=0.9)

    def test_resolve_automatic_soundtrack_prioritizes_local_library_and_respects_optouts(self):
        lib = self.home / "music-library"
        lib.mkdir()
        local = lib / "My Phonk Track.wav"
        local.write_bytes(b"authorized local recording bytes")
        fake_mus = dict(dur=12.0, bpm=132.0, rms=[-14.0] * 24)
        with patch.dict(os.environ, EDITOR_MUSIC_LIBRARY=str(lib)):
            # 1. Local library wins strictly #1
            mus, sound = picker.resolve_automatic_soundtrack(
                self.home, self.home, "football phonk", 0.8, None, [], 6.0, [], False,
                lambda *a: fake_mus, lambda *a: (1.5, dict(start=2.0, why="drop")), None, lambda *_: None, 1,
            )
            self.assertIs(mus, fake_mus)
            self.assertEqual(sound["source"], "authorized local library")
            self.assertFalse(sound.get("generated", False))

        # 2. Never substitutes for nomusic, original, named_song, or disabled fallback
        empty = self.home / "empty-lib"
        empty.mkdir()
        with patch.dict(os.environ, EDITOR_MUSIC_LIBRARY=str(empty)):
            for kw in (
                dict(nomusic=True),
                dict(original=True),
                dict(named_song="Artist - Missing Song"),
                dict(allow_starter_fallback=False),
            ):
                with self.subTest(**kw):
                    res = picker.resolve_automatic_soundtrack(
                        self.home, self.home, "football", 0.8, None, [], 6.0, [], False,
                        lambda *a: None, lambda *a: (1.0, dict(start=0.0, why="")), None, lambda *_: None, 1,
                        **kw,
                    )
                    self.assertEqual(res, (None, None))

        with patch.dict(os.environ, EDITOR_NO_STARTER_BEAT="1"):
            self.assertFalse(picker.starter_fallback_available())

    def test_starter_style_mapping_for_person_category_and_brief(self):
        self.assertEqual(picker.starter_style_for_brief("Ronaldo skills", category="football"), "hard_phonk")
        self.assertEqual(picker.starter_style_for_brief("UFC knockout", category="combat"), "hard_phonk")
        self.assertEqual(picker.starter_style_for_brief("Porsche GT3 night", category="cars"), "dark_aura")
        self.assertEqual(picker.starter_style_for_brief("emotional tribute", category="football"), "cinematic_emotional")
        self.assertEqual(picker.starter_style_for_brief("dark aura rapper", category="rap"), "dark_aura")
        self.assertEqual(picker.starter_style_for_brief("insane velocity edit", category="other"), "velocity_flow")


class TrendingEditMusicTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                EDITOR_DATA=str(self.home),
                EDITOR_NO_STARTER_BEAT="",
                EDITOR_ONLINE_MUSIC="1",
            )
        )

    def test_rank_trending_songs_filters_noise_and_scores_cross_platform_hits(self):
        edit_dna = {
            "dominant_style": "hard_phonk",
            "top_performers": [
                {
                    "platform": "tiktok",
                    "url": "https://www.tiktok.com/@a/video/1",
                    "song": "original sound - editor99",
                    "views": 9_000_000,
                    "likes": 900_000,
                    "engagement_rate": 0.1,
                    "inferred_style": "hard_phonk",
                },
                {
                    "platform": "instagram",
                    "url": "https://www.instagram.com/reel/abc/",
                    "audio": "Son original - creator",
                    "views": 4_000_000,
                    "likes": 300_000,
                    "engagement_rate": 0.08,
                },
                {
                    "platform": "tiktok",
                    "url": "https://www.tiktok.com/@b/video/2",
                    "song": "INTERWORLD - METAMORPHOSIS",
                    "views": 2_500_000,
                    "likes": 320_000,
                    "engagement_rate": 0.12,
                    "inferred_style": "hard_phonk",
                },
                {
                    "platform": "instagram",
                    "url": "https://www.instagram.com/reel/def/",
                    "song": "INTERWORLD - METAMORPHOSIS",
                    "views": 1_800_000,
                    "likes": 210_000,
                    "engagement_rate": 0.11,
                    "inferred_style": "hard_phonk",
                },
                {
                    "platform": "youtube",
                    "url": "https://www.youtube.com/watch?v=abcdefghijk",
                    "song": "Single Use Track",
                    "views": 50_000,
                    "likes": 2_000,
                    "engagement_rate": 0.04,
                },
            ],
            "audio_hints": ["Original Audio", "INTERWORLD - METAMORPHOSIS", "KSLV Noh - Override"],
            "structure_cues": {
                "common_audio_trends": [("INTERWORLD - METAMORPHOSIS", 2), ("Som original", 5)],
            },
        }
        trends = [
            {"title": "INTERWORLD - METAMORPHOSIS", "channels": 2, "views": 900_000, "platforms": ["youtube"], "newest_days": 10},
            {"title": "Avoided Song", "channels": 8, "views": 5_000_000, "platforms": ["tiktok", "instagram"], "newest_days": 2},
        ]
        ranked = picker.rank_trending_songs_from_edits(
            edit_dna=edit_dna,
            trends=trends,
            subject="Ronaldo",
            category="football",
            avoid_songs=["Avoided Song"],
            limit=5,
        )
        titles = [r["title"] for r in ranked]
        self.assertTrue(ranked)
        self.assertEqual(ranked[0]["title"], "INTERWORLD - METAMORPHOSIS")
        self.assertEqual(ranked[0]["platforms"], ["instagram", "tiktok", "youtube"])
        self.assertGreaterEqual(ranked[0]["uses"], 5)
        self.assertEqual(ranked[0]["source_url"], "https://www.tiktok.com/@b/video/2")
        self.assertIn("official audio", ranked[0]["query"])
        self.assertEqual(
            set(ranked[0].keys()),
            {"title", "query", "source_url", "platforms", "uses", "engagement", "score", "reason"},
        )
        self.assertNotIn("Avoided Song", titles)
        for t in titles:
            self.assertNotIn("original", t.lower())

    def test_fetch_trending_audio_respects_env_cache_and_ytdlp_fallback(self):
        cand = {
            "title": "INTERWORLD - METAMORPHOSIS",
            "query": "INTERWORLD - METAMORPHOSIS official audio",
            "source_url": "https://www.tiktok.com/@b/video/2",
        }
        # 1. EDITOR_ONLINE_MUSIC=0 disables download completely
        with patch.dict(os.environ, EDITOR_ONLINE_MUSIC="0"), patch.object(
            picker.subprocess, "run", side_effect=AssertionError("must not invoke yt-dlp")
        ):
            self.assertIsNone(picker.fetch_trending_audio(cand, self.home))

        # 2. Downloads via yt-dlp fallback to ytsearch3 when source_url fails, then caches
        calls = []

        def fake_run(cmd, **kw):
            calls.append(list(cmd))
            target = cmd[-1]
            out_tmpl = cmd[cmd.index("-o") + 1]
            if target.startswith("ytsearch3:"):
                out_file = Path(out_tmpl.replace("%(ext)s", "m4a"))
                out_file.write_bytes(b"FAKE_M4A_AUDIO_PAYLOAD_" * 120)
                return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
            return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"tiktok rate limited")

        with patch.dict(os.environ, EDITOR_MUSIC_LIBRARY=str(self.home / "empty-lib")), patch.object(
            picker.subprocess, "run", side_effect=fake_run
        ):
            fetched = picker.fetch_trending_audio(cand, self.home, ytdlp_prefix=["mock-ytdlp"], timeout=30)
            self.assertIsNotNone(fetched)
            self.assertTrue(fetched.is_file())
            self.assertEqual(fetched.suffix, ".m4a")
            self.assertEqual(fetched.parent, self.home / "trending_audio")
            self.assertEqual(len(calls), 2)
            self.assertIn("--max-filesize", calls[0])
            self.assertIn("25M", calls[0])
            self.assertEqual(calls[0][-1], cand["source_url"])
            self.assertEqual(calls[1][-1], f"ytsearch3:{cand['query']}")

            # Second call hits cache without invoking yt-dlp again
            cached = picker.fetch_trending_audio(cand, self.home, ytdlp_prefix=["mock-ytdlp"], timeout=30)
            self.assertEqual(cached, fetched)
            self.assertEqual(len(calls), 2)

    def test_resolve_automatic_soundtrack_three_tier_priority(self):
        # Populate local library so we prove Priority 1 (real trending song) beats BOTH library and starter
        lib = self.home / "music-library"
        lib.mkdir()
        local_track = lib / "Local Library Track.wav"
        local_track.write_bytes(b"local library audio bytes" * 80)

        trending_file = self.home / "fetched_trending.m4a"
        trending_file.write_bytes(b"real trending social audio bytes" * 80)

        edit_dna = {
            "dominant_style": "hard_phonk",
            "top_performers": [
                {
                    "platform": "tiktok",
                    "url": "https://www.tiktok.com/@edit/video/99",
                    "song": "KSLV Noh - Override",
                    "views": 3_200_000,
                    "likes": 450_000,
                    "inferred_style": "hard_phonk",
                },
                {
                    "platform": "instagram",
                    "url": "https://www.instagram.com/reel/xyz/",
                    "song": "KSLV Noh - Override",
                    "views": 1_100_000,
                    "likes": 120_000,
                    "inferred_style": "hard_phonk",
                },
            ],
        }

        def fake_prepare(path, seconds):
            p = Path(path)
            is_trend = p == trending_file
            en = np.concatenate([np.full(250, 0.20), np.full(750, 0.90)])
            return dict(
                path=str(p),
                dur=10.0,
                bpm=142.0 if is_trend else 120.0,
                rms=[-14.0] * 20,
                drop_abs=2.5,
                acc=dict(energy=en, bass=en * 0.9),
            )

        def fake_fit(mus, seconds, energy, style):
            return (1.6, dict(start=0.0, why="genuine drop at 25%"))

        # Priority 1: Online trending wins over local library & starter beat
        msgs = []
        with patch.dict(os.environ, EDITOR_MUSIC_LIBRARY=str(lib)):
            mus, sound = picker.resolve_automatic_soundtrack(
                self.home, self.home, "Ronaldo phonk edit", 0.85, None, [], 8.0, [], True,
                fake_prepare, fake_fit, None, msgs.append, 1,
                category="football",
                edit_dna=edit_dna,
                allow_online_trending=True,
                fetch_trending_fn=lambda cand, cdir: trending_file,
            )
        self.assertIsNotNone(mus)
        self.assertEqual(sound["source"], "trending edit research")
        self.assertEqual(sound["title"], "KSLV Noh - Override")
        self.assertEqual(sound["platforms"], ["instagram", "tiktok"])
        self.assertEqual(sound["uses"], 2)
        self.assertFalse(sound["generated"])
        self.assertIn("vibe", sound)
        self.assertIn(sound["vibe"]["mood"], sections.VALID_SONG_MOODS)
        self.assertTrue(sound["trend_reason"])

        # Priority 2: Offline / EDITOR_ONLINE_MUSIC=0 falls back to authorized local library
        with patch.dict(os.environ, EDITOR_MUSIC_LIBRARY=str(lib), EDITOR_ONLINE_MUSIC="0"):
            mus2, sound2 = picker.resolve_automatic_soundtrack(
                self.home, self.home, "Ronaldo phonk edit", 0.85, None, [], 8.0, [], True,
                fake_prepare, fake_fit, None, lambda *_: None, 1,
                category="football",
                edit_dna=edit_dna,
                allow_online_trending=True,
                fetch_trending_fn=lambda cand, cdir: (_ for _ in ()).throw(AssertionError("should not fetch offline")),
            )
        self.assertIsNotNone(mus2)
        self.assertEqual(sound2["source"], "authorized local library")
        self.assertFalse(sound2.get("generated", False))

        # Priority 3: Strict last resort — both online fetch fails AND empty library -> starter beat
        empty = self.home / "empty-lib"
        empty.mkdir()
        with patch.dict(os.environ, EDITOR_MUSIC_LIBRARY=str(empty)):
            mus3, sound3 = picker.resolve_automatic_soundtrack(
                self.home, self.home, "Ronaldo phonk edit", 0.85, None, [], 8.0, [], True,
                fake_prepare, fake_fit, None, lambda *_: None, 1,
                category="football",
                edit_dna=edit_dna,
                allow_online_trending=True,
                fetch_trending_fn=lambda cand, cdir: None,
            )
        self.assertIsNotNone(mus3)
        self.assertEqual(sound3["source"], picker.STARTER_FALLBACK_LABEL)
        self.assertTrue(sound3["generated"])


class SectionsDropAndVibeTests(unittest.TestCase):
    def test_drop_buildup_score_prioritizes_genuine_drop_in_20_to_40_percent(self):
        hz = 100.0
        dur = 30.0
        n = int(dur * hz)
        t = np.arange(n) / hz
        # Track layout:
        # [0..10s]: flat loud (0.85 energy, 0.80 bass) — NO buildup contrast
        # [10..13s]: quiet buildup (0.18 -> 0.32 energy, 0.10 bass)
        # [13..22s]: HUGE drop (0.92 energy, 0.90 bass)
        # [22..30s]: medium outro (0.50)
        energy = np.full(n, 0.50, dtype=np.float64)
        bass = np.full(n, 0.35, dtype=np.float64)
        energy[t < 10.0] = 0.85
        bass[t < 10.0] = 0.80
        build_mask = (t >= 10.0) & (t < 13.0)
        energy[build_mask] = np.linspace(0.16, 0.34, int(build_mask.sum()))
        bass[build_mask] = 0.10
        drop_mask = (t >= 13.0) & (t < 22.0)
        energy[drop_mask] = 0.92
        bass[drop_mask] = 0.90

        drops = sections.detect_energy_drops(energy, bass=bass, hz=hz)
        self.assertTrue(drops)
        self.assertAlmostEqual(drops[0]["time"], 13.0, delta=0.15)
        self.assertGreater(drops[0]["bass_jump"], 0.5)

        mus = dict(dur=dur, drop_abs=13.0, acc=dict(energy=energy, bass=bass))
        # Length = 10s:
        # start=10.0 -> drop at 13.0 -> 30% (IDEAL 20-40% with genuine quiet->loud drop!)
        # start=0.0  -> flat loud (no drop!)
        # start=6.0  -> drop at 70% (too late!)
        # start=12.5 -> drop at 5% (too early!)
        s_ideal, why_ideal, info_ideal = sections.drop_buildup_score(mus, 10.0, 10.0, hz=hz)
        s_flat, _, _ = sections.drop_buildup_score(mus, 0.0, 10.0, hz=hz)
        s_late, _, _ = sections.drop_buildup_score(mus, 6.0, 10.0, hz=hz)
        s_early, _, _ = sections.drop_buildup_score(mus, 12.5, 10.0, hz=hz)

        self.assertTrue(info_ideal["genuine"])
        self.assertAlmostEqual(info_ideal["pos"], 0.30, delta=0.02)
        self.assertTrue(any("ideal 20-40%" in w for w in why_ideal))
        self.assertGreater(s_ideal, s_flat + 0.8)
        self.assertGreater(s_ideal, s_late + 0.5)
        self.assertGreater(s_ideal, s_early + 0.5)

        ranked = sections.rank_sections(mus, 10.0, candidates=[0.0, 6.0, 10.0, 12.5], hz=hz)
        self.assertEqual(ranked[0]["start"], 10.0)

    def test_classify_song_vibe_for_real_and_starter_tracks(self):
        # 1. Slowed emotional piano track
        slow_en = np.concatenate([np.full(300, 0.15), np.full(700, 0.35)])
        v_emo = sections.classify_song_vibe(
            dict(dur=10.0, bpm=84.0, acc=dict(energy=slow_en, bass=slow_en * 0.4)),
            title="Interstellar Sad Piano (Slowed + Reverb)",
            tags=["piano", "emotional"],
        )
        self.assertEqual(v_emo["mood"], "emotional")
        self.assertTrue(v_emo["has_quiet_intro"])
        self.assertIn("piano", v_emo["genre_hints"])
        self.assertIn("slowed", v_emo["genre_hints"])

        # 2. 150 BPM aggressive phonk/drill track
        hard_en = np.concatenate([np.full(300, 0.25), np.full(700, 0.92)])
        hard_bs = np.concatenate([np.full(300, 0.12), np.full(700, 0.94)])
        v_phonk = sections.classify_song_vibe(
            dict(dur=10.0, bpm=150.0, drop_abs=3.0, acc=dict(energy=hard_en, bass=hard_bs)),
            title="METAMORPHOSIS Drift Phonk",
            tags=["phonk"],
        )
        self.assertEqual(v_phonk["mood"], "aggressive")
        self.assertGreater(v_phonk["drop_sharpness"], 0.6)
        self.assertTrue(v_phonk["has_quiet_intro"])
        self.assertIn("phonk", v_phonk["genre_hints"])

        # 3. Moody dark synth aura track
        v_dark = sections.classify_song_vibe(
            dict(dur=10.0, bpm=112.0, drop_abs=3.0, acc=dict(energy=hard_en * 0.65, bass=hard_bs * 0.8)),
            title="Dark Synthwave Night Aura",
            tags=["synthwave"],
        )
        self.assertEqual(v_dark["mood"], "dark")
        self.assertIn("synthwave", v_dark["genre_hints"])

        # 4. Every starter track classifies cleanly with valid schema and expected mood
        expected_moods = {
            "hard_phonk": "aggressive",
            "dark_aura": "dark",
            "velocity_flow": "hype",
            "cinematic_emotional": "emotional",
        }
        for st, exp_mood in expected_moods.items():
            mus = score.generate_starter_track(st, duration_s=10.0, seed=1)
            vibe = picker.classify_song_vibe(mus, title=st)
            self.assertEqual(set(vibe.keys()), {"bpm", "energy", "drop_sharpness", "has_quiet_intro", "mood", "genre_hints"})
            self.assertIn(vibe["mood"], sections.VALID_SONG_MOODS)
            self.assertEqual(vibe["mood"], exp_mood)
            self.assertTrue(0.0 <= vibe["energy"] <= 1.0)
            self.assertTrue(0.0 <= vibe["drop_sharpness"] <= 1.0)
            self.assertTrue(vibe["has_quiet_intro"])
            self.assertTrue(len(vibe["genre_hints"]) >= 1)


if __name__ == "__main__":
    unittest.main()
