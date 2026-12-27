"""Offline unit tests for multi-platform social discovery (TikTok, Instagram Reels, YouTube)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from studio import acquisition, discovery, social_sources as ss


class BuildSocialQueriesTests(unittest.TestCase):
    def test_distinguishes_raw_and_reference_queries_across_platforms(self):
        plan = ss.build_social_queries(
            "Kylian Mbappé",
            "football",
            "Kylian Mbappé velocity edit set to a phonk song",
            style_hint="velocity",
        )
        self.assertIn("tiktok", plan)
        self.assertIn("instagram", plan)
        self.assertIn("youtube", plan)
        self.assertTrue(plan["raw"])
        self.assertTrue(plan["reference"])

        tt_queries = {q["query"] for q in plan["tiktok"]}
        tt_ref = {q["query"] for q in plan["tiktok"] if q["purpose"] == "reference"}
        tt_raw = {q["query"] for q in plan["tiktok"] if q["purpose"] == "raw"}
        self.assertIn("#kylianmbappeedit", tt_ref)
        self.assertIn("#velocityedit", tt_ref)
        self.assertIn("#footballEdit", tt_ref)
        self.assertTrue(any(q["kind"] == "user" and q["query"].startswith("@") for q in plan["tiktok"]))
        self.assertTrue(any(q["kind"] == "search" for q in plan["tiktok"]))
        self.assertTrue(tt_raw)
        # Audio tail ("set to a phonk song") should not override explicit visual style into phonk
        self.assertNotIn("#phonkedit", tt_queries)

        ig_kinds = {q["kind"] for q in plan["instagram"]}
        self.assertIn("tag", ig_kinds)
        self.assertIn("reels", ig_kinds)
        self.assertTrue(any(q["query"] == "#kylianmbappeedit" and q["purpose"] == "reference" for q in plan["instagram"]))

        yt_raw = [q for q in plan["youtube"] if q["purpose"] == "raw"]
        yt_ref = [q for q in plan["youtube"] if q["purpose"] == "reference"]
        self.assertTrue(yt_raw)
        self.assertTrue(yt_ref)
        self.assertTrue(any("goals skills" in q["query"] for q in yt_raw))
        self.assertTrue(any("velocity" in q["query"] for q in yt_ref))

    def test_phonk_style_and_car_category_and_empty_subject(self):
        car_plan = ss.build_social_queries("Porsche GT3 RS", "car", "dark phonk night drive edit")
        tt_ref = {q["query"] for q in car_plan["tiktok"] if q["purpose"] == "reference"}
        self.assertIn("#phonkedit", tt_ref)
        self.assertIn("#caredit", tt_ref)
        self.assertIn("#porschegt3rsedit", tt_ref)

        empty = ss.build_social_queries("   ", "football", "edit")
        self.assertEqual(empty, {"tiktok": [], "instagram": [], "youtube": [], "raw": [], "reference": []})


class SocialSearchExtractorTests(unittest.TestCase):
    def test_cookies_arg_opt_in_only_and_validated(self):
        self.assertEqual(ss.cookies_from_browser_args({}), [])
        self.assertEqual(
            ss.cookies_from_browser_args({ss.COOKIES_ENV_VAR: "chrome"}),
            ["--cookies-from-browser", "chrome"],
        )
        self.assertEqual(
            ss.cookies_from_browser_args({ss.COOKIES_ENV_VAR: "firefox:Default"}),
            ["--cookies-from-browser", "firefox:Default"],
        )
        # Reject unknown browser or shell metacharacters
        self.assertEqual(ss.cookies_from_browser_args({ss.COOKIES_ENV_VAR: "chrome;whoami"}), [])
        self.assertEqual(ss.cookies_from_browser_args({ss.COOKIES_ENV_VAR: "unknownbrowser"}), [])

    def test_search_tiktok_tag_user_and_cookies_env(self):
        payload = {
            "entries": [
                {
                    "id": "7312345678901234567",
                    "url": "https://www.tiktok.com/@footyedits/video/7312345678901234567",
                    "title": "Messi insane velocity edit #messiedit #velocityedit",
                    "uploader": "FootyEdits",
                    "uploader_id": "footyedits",
                    "duration": 18,
                    "view_count": 2500000,
                    "width": 1080,
                    "height": 1920,
                    "track": "Memory Reboot",
                    "artist": "VOJ",
                }
            ]
        }
        proc = SimpleNamespace(returncode=0, stdout=json.dumps(payload).encode("utf-8"), stderr=b"")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ss.COOKIES_ENV_VAR, None)
            with mock.patch("subprocess.run", return_value=proc) as run:
                rows = ss.search_tiktok("#messiedit", limit=10, ytdlp_prefix=["yt-dlp"])
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[0], "yt-dlp")
        self.assertIn("--flat-playlist", cmd)
        self.assertIn("-J", cmd)
        self.assertNotIn("--cookies-from-browser", cmd)
        self.assertEqual(cmd[-1], "https://www.tiktok.com/tag/messiedit")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "tiktok:7312345678901234567")
        self.assertEqual(rows[0]["platform"], "tiktok")
        self.assertTrue(rows[0]["is_vertical"])
        self.assertEqual(rows[0]["aspect_hint"], "9:16")
        self.assertEqual(rows[0]["song"], "VOJ - Memory Reboot")

        # User handle URL + explicit browser cookie opt-in
        with mock.patch.dict(os.environ, {ss.COOKIES_ENV_VAR: "edge"}):
            with mock.patch("subprocess.run", return_value=proc) as run:
                ss.search_tiktok("@footyedits", limit=5, ytdlp_prefix=["yt-dlp"])
        cmd2 = run.call_args.args[0]
        self.assertIn("--cookies-from-browser", cmd2)
        self.assertIn("edge", cmd2)
        self.assertEqual(cmd2[-1], "https://www.tiktok.com/@footyedits")

    def test_search_tiktok_stops_immediately_on_captcha_no_bypass(self):
        blocked = SimpleNamespace(
            returncode=1,
            stdout=b"",
            stderr=b"ERROR: [TikTok] Captcha required; verify you are human",
        )
        with mock.patch("subprocess.run", return_value=blocked) as run, \
             mock.patch.object(ss, "_tiktok_oembed_fallback", side_effect=AssertionError("must not bypass")):
            rows = ss.search_tiktok("messi edit", limit=10, ytdlp_prefix=["yt-dlp"])
        self.assertEqual(rows, [])
        # Must NOT retry the secondary search/video target after CAPTCHA block
        self.assertEqual(run.call_count, 1)

    def test_search_tiktok_direct_url_oembed_fallback_on_non_auth_error(self):
        failed = SimpleNamespace(returncode=1, stdout=b"", stderr=b"ERROR: temporary extractor parse error")
        oembed_body = json.dumps({
            "title": "Clean direct clip #messiedit",
            "author_name": "CreatorOne",
            "author_url": "https://www.tiktok.com/@creatorone",
            "width": 1080,
            "height": 1920,
        }).encode("utf-8")
        conn = mock.MagicMock()
        conn.getresponse.return_value.status = 200
        conn.getresponse.return_value.read.return_value = oembed_body
        url = "https://www.tiktok.com/@creatorone/video/7399999999999999999"
        with mock.patch("subprocess.run", return_value=failed), \
             mock.patch.object(ss.http.client, "HTTPSConnection", return_value=conn):
            rows = ss.search_tiktok(url, limit=5, ytdlp_prefix=["yt-dlp"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "tiktok:7399999999999999999")
        self.assertEqual(rows[0]["channel"], "CreatorOne")

    def test_search_instagram_hashtag_profile_and_auth_wall_stop(self):
        ig_payload = "\n".join([
            json.dumps({
                "id": "C8xYz12AbCd",
                "url": "https://www.instagram.com/reel/C8xYz12AbCd/",
                "title": "Messi cold aura reel #messiedit #auraedit",
                "uploader": "ReelsCraft",
                "duration": 15.0,
                "view_count": 410000,
                "width": 1080,
                "height": 1920,
            }),
        ]).encode("utf-8")
        ok_proc = SimpleNamespace(returncode=0, stdout=ig_payload, stderr=b"")
        with mock.patch("subprocess.run", return_value=ok_proc) as run:
            rows = ss.search_instagram("#messiedit", limit=8, ytdlp_prefix=["yt-dlp"])
        self.assertEqual(run.call_args.args[0][-1], "https://www.instagram.com/explore/tags/messiedit/")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "instagram:C8xYz12AbCd")
        self.assertEqual(rows[0]["platform"], "instagram")
        self.assertEqual(rows[0]["url"], "https://www.instagram.com/reel/C8xYz12AbCd/")

        with mock.patch("subprocess.run", return_value=ok_proc) as run:
            ss.search_instagram("@reelscraft", limit=8, ytdlp_prefix=["yt-dlp"])
        self.assertEqual(run.call_args.args[0][-1], "https://www.instagram.com/reelscraft/reels/")

        login_wall = SimpleNamespace(returncode=1, stdout=b"", stderr=b"ERROR: [Instagram] Login required")
        with mock.patch("subprocess.run", return_value=login_wall):
            self.assertEqual(ss.search_instagram("#messiedit", ytdlp_prefix=["yt-dlp"]), [])

    def test_expired_deadline_skips_subprocess(self):
        past = time.monotonic() - 1.0
        with mock.patch("subprocess.run", side_effect=AssertionError("must not spawn after deadline")):
            self.assertEqual(ss.search_tiktok("#messiedit", deadline=past), [])
            self.assertEqual(ss.search_instagram("#messiedit", deadline=past), [])


class DiscoverMultiplatformTests(unittest.TestCase):
    def test_multiplatform_normalization_dedup_and_vertical_ranking(self):
        def fake_tt(query, limit):
            return [
                {
                    "id": "7311111111111111111",
                    "url": "https://www.tiktok.com/@ed/video/7311111111111111111",
                    "title": "Messi velocity edit 4k goals #messiedit #velocityedit",
                    "uploader": "EdMaster",
                    "duration": 16.0,
                    "view_count": 1200000,
                    "width": 1080,
                    "height": 1920,
                    "track": "Metamorphosis",
                    "artist": "INTERWORLD",
                },
                {
                    "id": "7322222222222222222",
                    "url": "https://www.tiktok.com/@clips/video/7322222222222222222",
                    "title": "Messi raw match highlights 4k clips #messiclips",
                    "uploader": "MatchClips",
                    "duration": 24.0,
                    "view_count": 300000,
                    "width": 1080,
                    "height": 1920,
                },
            ]

        def fake_ig(query, limit):
            return [
                # Cross-platform repost of the exact same title & duration (lower res -> loses to TikTok copy)
                {
                    "id": "C9repost001",
                    "url": "https://www.instagram.com/reel/C9repost001/",
                    "title": "Messi velocity edit 4k goals #reels #footballEdit",
                    "uploader": "EdMasterIG",
                    "duration": 16.4,
                    "view_count": 150000,
                    "width": 720,
                    "height": 1280,
                },
                {
                    "id": "C9unique002",
                    "url": "https://www.instagram.com/reel/C9unique002/",
                    "title": "Messi training skills vertical reel #messiedit #auraedit",
                    "uploader": "IGFooty",
                    "duration": 20.0,
                    "view_count": 500000,
                    "width": 1080,
                    "height": 1920,
                },
            ]

        def fake_yt(query, limit):
            return [
                {
                    "id": "dQw4w9WgXcQ",
                    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                    "title": "Messi goals skills landscape 480p",
                    "channel": "FootyYT",
                    "duration": 45.0,
                    "views": 200000,
                    "width": 854,
                    "height": 480,
                },
                {
                    "id": "abcDEF12345",
                    "url": "https://www.youtube.com/shorts/abcDEF12345",
                    "title": "Messi velocity edit shorts #messiedit",
                    "channel": "ShortsPro",
                    "duration": 19.0,
                    "views": 800000,
                    "width": 1080,
                    "height": 1920,
                },
            ]

        result = ss.discover_multiplatform(
            "Messi",
            "football",
            "Messi velocity edit",
            limit_per_platform=8,
            yt_search_fn=fake_yt,
            tiktok_search_fn=fake_tt,
            instagram_search_fn=fake_ig,
            style_hint="velocity",
            target_vertical=True,
        )
        cands = result["candidates"]
        self.assertGreaterEqual(len(cands), 4)
        required_keys = {
            "id", "platform", "url", "title", "channel", "duration",
            "views", "aspect_hint", "is_vertical", "purpose", "rel",
        }
        for c in cands:
            self.assertTrue(required_keys.issubset(c.keys()))

        # Cross-platform repost C9repost001 should be deduplicated into the higher-res TikTok item
        ids = [c["id"] for c in cands]
        self.assertIn("tiktok:7311111111111111111", ids)
        self.assertNotIn("instagram:C9repost001", ids)
        tt_winner = next(c for c in cands if c["id"] == "tiktok:7311111111111111111")
        self.assertIn("instagram", tt_winner.get("also_on", []))

        # Vertical 1080x1920 clips must outrank landscape 480p YouTube clip when targeting vertical
        yt_land = next(c for c in cands if c["id"] == "dQw4w9WgXcQ")
        self.assertGreater(tt_winner["rel"], yt_land["rel"])
        self.assertTrue(cands[0]["is_vertical"])

        # Edit DNA should be populated from discovered reference edits
        dna = result["edit_dna"]
        self.assertGreater(dna["sample_count"], 0)
        self.assertIn("velocity", dna["detected_styles"])
        self.assertIn("INTERWORLD - Metamorphosis", dna["audio_hints"])

    def test_graceful_fallback_when_tiktok_blocks_and_instagram_errors(self):
        def blocked_tt(q, limit):
            raise RuntimeError("HTTP Error 429: rate limit exceeded")

        def broken_ig(q, limit):
            raise OSError("network unreachable")

        def healthy_yt(q, limit):
            return [{
                "id": "ytClip12345",
                "title": "Messi goals highlights 4k",
                "channel": "SoccerHD",
                "duration": 35.0,
                "views": 900000,
                "width": 1920,
                "height": 1080,
            }]

        result = ss.discover_multiplatform(
            "Messi",
            "football",
            "Messi highlights",
            yt_search_fn=healthy_yt,
            tiktok_search_fn=blocked_tt,
            instagram_search_fn=broken_ig,
        )
        self.assertFalse(result["platform_status"]["tiktok"]["ok"])
        self.assertTrue(result["platform_status"]["tiktok"]["blocked"])
        self.assertFalse(result["platform_status"]["instagram"]["ok"])
        self.assertTrue(result["platform_status"]["youtube"]["ok"])
        self.assertEqual([c["id"] for c in result["candidates"]], ["ytClip12345"])


class ExtractEditDnaTests(unittest.TestCase):
    def test_measured_metrics_and_candidate_summary(self):
        measured = [
            {
                "platform": "tiktok",
                "duration": 15.0,
                "shot_main": 0.38,
                "is_vertical": True,
                "aspect_hint": "9:16",
                "hashtags": ["velocityedit", "messiedit", "footballedit"],
                "views": 1800000,
                "song": "Artist A - Track One",
            },
            {
                "platform": "instagram",
                "duration": 19.0,
                "shot_main": 0.42,
                "is_vertical": True,
                "aspect_hint": "9:16",
                "hashtags": ["velocityedit", "messiedit"],
                "views": 600000,
                "song": "original sound - user123",  # must be ignored
            },
            {
                "platform": "youtube",
                "duration": 21.0,
                "cut_density": 2.5,  # 0.40s shot
                "aspect": 0.5625,
                "title": "Insane Messi edit #velocityedit #phonkedit Song: Artist B - Track Two",
                "views": 900000,
            },
        ]
        dna = ss.extract_edit_dna(measured)
        self.assertEqual(dna["sample_count"], 3)
        self.assertEqual(dna["shot_length_source"], "measured")
        self.assertAlmostEqual(dna["median_shot_length"], 0.4, places=3)
        self.assertEqual(dna["pace_tier"], "insane")
        self.assertEqual(dna["vertical_ratio"], 1.0)
        self.assertEqual(dna["dominant_aspect"], "9:16")
        self.assertEqual(dna["common_hashtags"][0], "velocityedit")
        self.assertEqual(dna["recommended_style"], "velocity")
        self.assertEqual(dna["audio_hints"], ["Artist A - Track One", "Artist B - Track Two"])
        self.assertEqual(dna["median_views"], 900000)

    def test_empty_input_returns_safe_defaults(self):
        dna = ss.extract_edit_dna([])
        self.assertEqual(dna["sample_count"], 0)
        self.assertEqual(dna["confidence"], 0.0)
        self.assertEqual(dna["pace_tier"], "medium")
        self.assertIsNone(dna["median_duration"])
        self.assertEqual(dna["top_performers"], [])
        self.assertEqual(dna["style_distribution"], {})
        self.assertEqual(dna["dominant_style"], "cinematic")
        self.assertTrue(dna["restraint_cues"]["avoid_over_effecting"])
        self.assertIn("hook_window_s", dna["structure_cues"])

    def test_rank_top_performing_references_signals_and_platform_diversity(self):
        now_ts = 1798156800.0
        candidates = [
            # Strong recent TikTok hit
            {
                "id": "tiktok:1000000000000001",
                "platform": "tiktok",
                "url": "https://www.tiktok.com/video/1000000000000001",
                "title": "Viral Messi edit #cinematicedit",
                "views": 3200000,
                "likes": 420000,
                "duration": 24.0,
                "upload_date": "20261220",
                "song": "Hans Zimmer - Time",
            },
            # Second strong TikTok hit
            {
                "id": "tiktok:1000000000000002",
                "platform": "tiktok",
                "url": "https://www.tiktok.com/video/1000000000000002",
                "title": "Another Messi edit #cinematicedit",
                "views": 2100000,
                "likes": 250000,
                "duration": 26.0,
                "upload_date": "20261215",
            },
            # Strong Instagram Reels hit
            {
                "id": "instagram:IGhit00001",
                "platform": "instagram",
                "url": "https://www.instagram.com/reel/IGhit00001/",
                "title": "Messi cold aura reel #auraedit",
                "views": 950000,
                "likes": 115000,
                "duration": 20.0,
                "upload_date": "20261218",
                "song": "M83 - Solitude",
            },
            # Strong YouTube Shorts hit
            {
                "id": "ytHit123456",
                "platform": "youtube",
                "url": "https://www.youtube.com/shorts/ytHit123456",
                "title": "Messi film edit #cinematicedit",
                "views": 1100000,
                "likes": 95000,
                "duration": 28.0,
                "upload_date": "20261210",
            },
            # Tiny-view spam with artificially high 66% like ratio (must NOT outrank real hits)
            {
                "id": "tiktok:9999999999999999",
                "platform": "tiktok",
                "url": "https://www.tiktok.com/video/9999999999999999",
                "title": "Spam phonk #phonkedit",
                "views": 3,
                "likes": 2,
                "duration": 10.0,
                "upload_date": "20261225",
            },
        ]
        top3 = ss.rank_top_performing_references(candidates, limit=3, prefer_diversity=True, now_ts=now_ts)
        self.assertEqual(len(top3), 3)
        self.assertEqual(top3[0]["id"], "tiktok:1000000000000001")
        # Platform diversity ensures TikTok, Instagram, and YouTube leaders are all represented in top 3
        self.assertEqual({r["platform"] for r in top3}, {"tiktok", "instagram", "youtube"})
        # Tiny 3-view spam must never be in top 3
        self.assertNotIn("tiktok:9999999999999999", [r["id"] for r in top3])
        self.assertGreater(top3[0]["engagement_rate"], 0.1)
        self.assertGreater(top3[0]["performance_score"], 0.7)
        self.assertEqual(top3[0]["audio"], "Hans Zimmer - Time")
        self.assertEqual(top3[0]["inferred_style"], "cinematic")

    def test_extract_edit_dna_performance_weighted_style_and_restraint_cues(self):
        now_ts = 1798156800.0
        # 5 low-view phonk uploads vs 2 massive viral cinematic edits
        items = [
            {
                "id": f"tiktok:10000000000000{i}",
                "platform": "tiktok",
                "title": f"Low view edit {i} #phonkedit",
                "views": 80,
                "likes": 2,
                "duration": 12.0,
                "is_vertical": True,
                "upload_date": "20250101",
            }
            for i in range(5)
        ] + [
            {
                "id": "tiktok:2000000000000001",
                "platform": "tiktok",
                "title": "Masterpiece tribute #cinematicedit #storyedit",
                "views": 4500000,
                "likes": 620000,
                "duration": 30.0,
                "is_vertical": True,
                "upload_date": "20261222",
                "song": "Interstellar - Main Theme",
            },
            {
                "id": "instagram:C9viralFilm1",
                "platform": "instagram",
                "title": "Clean cinema reel #cinematicedit",
                "views": 2800000,
                "likes": 340000,
                "duration": 28.0,
                "is_vertical": True,
                "upload_date": "20261221",
                "song": "Interstellar - Main Theme",
            },
        ]
        dna = ss.extract_edit_dna(items, now_ts=now_ts)
        # Performance-weighted style MUST pick cinematic (NOT unweighted phonk majority!)
        self.assertEqual(dna["dominant_style"], "cinematic")
        self.assertEqual(dna["recommended_style"], "cinematic")
        self.assertGreater(dna["style_distribution"]["cinematic"], dna["style_distribution"].get("phonk", 0.0))
        self.assertEqual(dna["restraint_cues"]["profile"], "clean_cut_cinematic")
        self.assertGreaterEqual(dna["restraint_cues"]["clean_cut_ratio"], 0.75)
        self.assertTrue(dna["restraint_cues"]["avoid_over_effecting"])
        self.assertEqual(dna["top_performers"][0]["id"], "tiktok:2000000000000001")
        self.assertEqual(dna["structure_cues"]["common_audio_trends"][0], "Interstellar - Main Theme")
        self.assertGreaterEqual(dna["structure_cues"]["typical_duration"], 25.0)


class DetectPlatformCropBoxTests(unittest.TestCase):
    def test_detects_letterbox_bars_including_16x9_in_9x16(self):
        # 180x320 vertical frame with 100px black bars top and bottom (~37.5% active center)
        rng = np.random.default_rng(7)
        frame = np.zeros((320, 180, 3), dtype=np.uint8)
        frame[100:220, :, :] = rng.integers(60, 210, size=(120, 180, 3), dtype=np.uint8)

        res = ss.detect_platform_crop_box(frame, platform="tiktok", remove_watermark=False)
        self.assertTrue(res["cropped"])
        self.assertEqual(res["bars"]["top"], 100)
        self.assertEqual(res["bars"]["bottom"], 100)
        self.assertEqual(res["bars"]["left"], 0)
        self.assertEqual(res["bars"]["right"], 0)
        self.assertEqual(res["box"], (0, 100, 180, 220))
        self.assertEqual((res["w"], res["h"]), (180, 120))

    def test_detects_pillarbox_bars_and_preserves_all_black_frame(self):
        rng = np.random.default_rng(11)
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        frame[:, 90:230, :] = rng.integers(50, 220, size=(180, 140, 3), dtype=np.uint8)

        res = ss.detect_platform_crop_box(frame, remove_watermark=False)
        self.assertEqual(res["box"], (90, 0, 230, 180))

        # All-black frame must NOT collapse to 0x0
        black = np.zeros((180, 320, 3), dtype=np.uint8)
        res_black = ss.detect_platform_crop_box(black)
        self.assertEqual(res_black["box"], (0, 0, 320, 180))
        self.assertFalse(res_black["cropped"])

    def test_detects_corner_watermark_and_ui_safe_margins(self):
        # Calm mid-gray scene with a sharp bright TikTok-like logo+text watermark in bottom-right
        frame = np.full((320, 180, 3), 90, dtype=np.uint8)
        # Draw high-contrast alternating bright strokes in bottom-right corner
        wm_y = slice(296, 316)
        frame[wm_y, 132:174:2, :] = 250
        frame[wm_y, 133:174:4, 0] = 255
        frame[wm_y, 133:174:4, 2] = 40

        res = ss.detect_platform_crop_box(frame, platform="tiktok", remove_bars=False, remove_watermark=True)
        self.assertTrue(res["watermark_detected"])
        self.assertIn("bottom_right", res["watermark_regions"])
        self.assertLess(res["box"][3], 320)

        # UI safe margin application
        safe = ss.detect_platform_crop_box(
            np.full((320, 180, 3), 120, dtype=np.uint8),
            platform="instagram",
            remove_bars=False,
            remove_watermark=False,
            apply_ui_safe_margin=True,
        )
        self.assertEqual(safe["box"], safe["ui_safe_box"])
        self.assertGreater(safe["x"], 0)
        self.assertLess(safe["box"][2], 180)
        self.assertLess(safe["box"][3], 320)

        with self.assertRaises(ValueError):
            ss.detect_platform_crop_box(np.zeros((2, 2), dtype=np.uint8))


class AcquisitionAndDiscoveryMultiplatformTests(unittest.TestCase):
    def test_acquisition_multiplatform_ids_urls_and_query_plan(self):
        self.assertTrue(acquisition.is_valid_candidate_id("dQw4w9WgXcQ"))
        self.assertTrue(acquisition.is_valid_candidate_id("tiktok:7312345678901234567"))
        self.assertTrue(acquisition.is_valid_candidate_id("instagram:C8xYz12AbCd"))
        self.assertFalse(acquisition.is_valid_candidate_id("../evil"))

        self.assertEqual(acquisition.candidate_platform("tiktok:7312345678901234567"), "tiktok")
        self.assertEqual(acquisition.candidate_platform("instagram:C8xYz12AbCd"), "instagram")
        self.assertEqual(
            acquisition.canonical_candidate_url("tiktok:7312345678901234567"),
            "https://www.tiktok.com/video/7312345678901234567",
        )
        self.assertEqual(
            acquisition.canonical_candidate_url("instagram:C8xYz12AbCd"),
            "https://www.instagram.com/reel/C8xYz12AbCd/",
        )

        # Multi-platform query plan includes all requested platforms
        mp = acquisition.multiplatform_query_plan("Ava Star", "football", "Ava Star velocity edit")
        plats = {row["platform"] for row in mp}
        self.assertEqual(plats, {"youtube", "tiktok", "instagram"})

        # Verified coverage accepts TikTok & Instagram canonical IDs as distinct sources
        receipts = [
            {
                "vid": "tiktok:7312345678901234567",
                "sha256": hashlib.sha256(b"tt").hexdigest(),
                "duration": 10.0,
                "identity": "verified",
                "quality": "verified",
                "relevance": "verified",
                "windows": [{"start": 0.0, "end": 10.0}],
            },
            {
                "vid": "instagram:C8xYz12AbCd",
                "sha256": hashlib.sha256(b"ig").hexdigest(),
                "duration": 10.0,
                "identity": "verified",
                "quality": "verified",
                "relevance": "verified",
                "windows": [{"start": 0.0, "end": 10.0}],
            },
        ]
        cov = acquisition.verified_coverage(receipts, length=10, clip_len=5)
        self.assertEqual(cov["sources"], 2)
        self.assertTrue(cov["met"])

    def test_discovery_catalog_supports_tiktok_and_instagram_and_multiplatform_page(self):
        now = 1798156800
        with tempfile.TemporaryDirectory() as td, discovery.Catalog(td, lambda: now) as cat:
            tt_row = {
                "kind": "creator_supplied",
                "platform": "tiktok",
                "id": "tiktok:7312345678901234567",
                "url": "https://www.tiktok.com/@creator/video/7312345678901234567",
                "title": "Car night edit",
                "channel_id": "tt:@creator",
                "creator": "Creator",
                "views": 120000,
                "likes": 9000,
                "provenance": "https://example.org/grant",
                "observed_at": discovery._iso(now),
                "genre": "cars",
                "subject": "gt3rs",
                "cohort": "all",
            }
            ig_row = {
                "kind": "licensed_catalog",
                "platform": "instagram",
                "id": "instagram:C8xYz12AbCd",
                "url": "https://www.instagram.com/reel/C8xYz12AbCd/",
                "title": "GT3RS rolling reel",
                "channel_id": "ig:@carreels",
                "creator": "CarReels",
                "views": 85000,
                "likes": 4200,
                "provenance": "https://example.org/grant",
                "observed_at": discovery._iso(now),
                "genre": "cars",
                "subject": "gt3rs",
                "cohort": "all",
            }
            bad_tt = dict(tt_row, id="tiktok:7312345678901234568", url="https://evil.example/video/1")
            res = cat.import_records([tt_row, ig_row, bad_tt])
            self.assertEqual(res, {"accepted_rows": 2, "rejected_rows": 1})
            cands = cat.report("cars", subject="gt3rs")["candidates"]
            self.assertEqual({c["platform"] for c in cands}, {"tiktok", "instagram"})

        # Ephemeral discovery.multiplatform_page
        with mock.patch.object(
            ss,
            "_search_tiktok_with_status",
            return_value=(
                [{
                    "id": "7312345678901234567",
                    "url": "https://www.tiktok.com/@u/video/7312345678901234567",
                    "title": "BMW phonk edit #phonkedit",
                    "uploader": "CarGod",
                    "duration": 15.0,
                    "view_count": 500000,
                }],
                {"ok": True, "blocked": False, "error": None},
            ),
        ), mock.patch.object(
            ss,
            "_search_instagram_with_status",
            return_value=([], {"ok": False, "blocked": True, "error": "blocked_or_auth_required"}),
        ):
            page = discovery.multiplatform_page(
                "cars",
                "BMW",
                yt_search_fn=lambda q, lim: [],
            )
        self.assertEqual(page["evidence"], "discovery_only")
        self.assertEqual(len(page["candidates"]), 1)
        self.assertEqual(page["candidates"][0]["platform"], "tiktok")
        self.assertIn("edit_dna", page)


if __name__ == "__main__":
    unittest.main()
