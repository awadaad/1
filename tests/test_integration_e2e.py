"""End-to-end integration tests covering Phase 1 bug fixes and the full Phase 2
integrated pipeline (social DNA -> AI Director Brain -> starter/library audio ->
SFX & -14 LUFS mastering -> GPU/CPU FX & transitions -> real FFmpeg MP4 render
-> ffprobe + ebur128 verification)."""
import http.client
import json
import os
import re
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np


def _make_synthetic_clip(path: Path, *, w=640, h=360, fps=30, duration_s=5.0, seed=0):
    """Create a rich moving visual MP4 clip with distinct color & motion peaks (no audio)."""
    import editor_ai as e
    n_frames = int(round(duration_s * fps))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    raw = path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), fourcc, fps, (w, h))
    assert writer.isOpened(), "VideoWriter failed to open"
    rng = np.random.default_rng(seed)
    base_hue = (seed * 67) % 180
    for i in range(n_frames):
        t = i / fps
        frame = np.zeros((h, w, 3), np.uint8)
        # Animated gradient background so frames are never static/frozen
        x_grad = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        y_grad = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        wave = 0.5 + 0.5 * np.sin(2.0 * np.pi * (x_grad * 2.0 + t * 0.9 + seed * 0.3))
        frame[..., 0] = np.clip(40 + 110 * wave + 35 * y_grad, 0, 255).astype(np.uint8)
        frame[..., 1] = np.clip(35 + 90 * (1.0 - wave) + 45 * x_grad, 0, 255).astype(np.uint8)
        frame[..., 2] = np.clip(55 + 120 * np.cos(t * 1.3 + base_hue * 0.05) ** 2 * y_grad, 0, 255).astype(np.uint8)
        # Moving subject circle + high-contrast accent bar for motion & framing tracking
        cx = int(w * (0.25 + 0.50 * (0.5 + 0.5 * np.sin(t * 2.1 + seed))))
        cy = int(h * (0.35 + 0.25 * np.cos(t * 1.5 + seed)))
        cv2.circle(frame, (cx, cy), max(18, h // 8), (220, 235, 250), -1)
        cv2.circle(frame, (cx, cy), max(10, h // 14), (40 + (seed * 50) % 180, 90, 220), -1)
        bx = int((i * 11 + seed * 40) % max(1, w - 40))
        cv2.rectangle(frame, (bx, h - 38), (bx + 36, h - 14), (245, 210, 80), -1)
        writer.write(frame)
    writer.release()
    # Transcode cleanly to H.264 yuv420p so FFmpeg seeks accurately
    proc = subprocess.run(
        [e.FFMPEG, "-y", "-v", "error", "-nostdin", "-i", str(raw),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-an", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    raw.unlink(missing_ok=True)
    assert proc.returncode == 0, proc.stderr


class Phase1ReliabilityTests(unittest.TestCase):
    def test_save_cfg_is_thread_safe_and_atomic(self):
        import editor_ai as e
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "nested" / "config.json"
            errors = []
            with patch.object(e, "CFG_PATH", cfg_path):
                def worker(idx):
                    try:
                        for j in range(15):
                            e.save_cfg({"worker": idx, "iter": j, "chats": {str(idx): {"length": 15 + j}}})
                    except Exception as ex:
                        errors.append(ex)
                threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=15)
            self.assertEqual(errors, [])
            self.assertTrue(cfg_path.is_file())
            parsed = json.loads(cfg_path.read_text("utf-8"))
            self.assertIn("worker", parsed)
            leftover_tmps = list(cfg_path.parent.glob("*.tmp"))
            self.assertEqual(leftover_tmps, [])

    def test_gather_broll_disabled_spends_zero_searches(self):
        import editor_ai as e
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "broll"
            with patch.object(e, "_search", side_effect=AssertionError("should not search when disabled")):
                out = e.gather_broll(dest, category="gym", enabled=False)
            self.assertEqual(out, [])
            self.assertFalse(dest.exists())

    def test_hq_server_range_validation_and_no_winget_install(self):
        import editor_ai as e
        with tempfile.TemporaryDirectory() as td:
            payload = bytes(range(256)) * 4  # 1024 bytes
            sample = Path(td) / "edit.mp4"
            sample.write_bytes(payload)
            with patch.object(e, "TUNNEL_MODE", "off"):
                srv = e.HQServer(port=0)
            try:
                self.assertIsNotNone(srv.httpd)
                port = srv.httpd.server_address[1]
                tok = srv.add(sample)
                url = f"/dl/{tok}/edit.mp4"

                # 1. Valid partial range
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", url, headers={"Range": "bytes=10-19"})
                resp = conn.getresponse()
                body = resp.read()
                self.assertEqual(resp.status, 206)
                self.assertEqual(resp.getheader("Content-Range"), "bytes 10-19/1024")
                self.assertEqual(body, payload[10:20])
                conn.close()

                # 2. Clamped end range (end >= size -> clamped to size - 1)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", url, headers={"Range": "bytes=1000-99999"})
                resp = conn.getresponse()
                body = resp.read()
                self.assertEqual(resp.status, 206)
                self.assertEqual(resp.getheader("Content-Range"), "bytes 1000-1023/1024")
                self.assertEqual(body, payload[1000:])
                conn.close()

                # 3. Invalid ranges -> 416 Range Not Satisfiable
                for bad_range in ("bytes=500-200", "bytes=2000-2100", "bytes=-0", "bytes=abc-def"):
                    with self.subTest(bad_range=bad_range):
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                        conn.request("GET", url, headers={"Range": bad_range})
                        resp = conn.getresponse()
                        resp.read()
                        self.assertEqual(resp.status, 416)
                        self.assertEqual(resp.getheader("Content-Range"), "bytes */1024")
                        conn.close()

                # 4. _tunnel never runs winget install
                with patch.object(e.shutil, "which", side_effect=lambda name: "winget.exe" if name == "winget" else None), \
                     patch.object(e.subprocess, "run", side_effect=AssertionError("must not invoke winget")) as run_mock, \
                     patch.object(Path, "exists", return_value=False):
                    srv._tunnel()
                run_mock.assert_not_called()
            finally:
                if srv.httpd:
                    srv.httpd.shutdown()
                    srv.httpd.server_close()

    def test_wide_action_identity_fallback_vs_strict_id_env(self):
        import editor_ai as e
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "action.mp4"
            _make_synthetic_clip(src, w=320, h=180, fps=30, duration_s=4.0, seed=11)
            target = np.array([1.0, 0.0], np.float32)
            ref = {"entity_bound": True, "emb": target}
            real_analyze = e.analyze

            def wide_analyze(path, info, progress):
                an = real_analyze(path, info, progress)
                # Wide/action footage: zero close-up faces detected -> 0s confirmed, 0 rejected
                an["embs"] = []
                an["fobs"] = []
                return an

            common = dict(
                W=160, H=96, FPS=30, _ENC="libx264", AI_MODE="off",
                set_format=Mock(), CACHE=root, DATA=root, OUT_DIR=root,
                face_detector=Mock(return_value=None), person_segmenter=Mock(return_value=None),
                person_size=Mock(return_value=None), vision_describe=Mock(return_value=None),
                aesthetic_scores=Mock(return_value=None), transcribe=Mock(return_value=([], [], None)),
                analyze=Mock(side_effect=wide_analyze), wikidata_is_human=Mock(return_value=True),
                fetch_facts=Mock(return_value=[]), library_add=Mock(return_value=0),
                reference_identity=Mock(return_value=ref),
                automatic_music=Mock(return_value=(None, None)),
                plan_montage=Mock(side_effect=e.UserError("reached-planning-ok")),
            )

            # Default mode: falls back gracefully past the < 2.0s face check with warning
            msgs = []
            with patch.multiple(e, **common), patch.dict(e.AI, {"ok": False}), \
                 patch.dict(os.environ, {"EDITOR_STRICT_ID": "", "EDITOR_SCENES": "off", "EDITOR_RIFE": "off"}):
                with self.assertRaisesRegex(e.UserError, "reached-planning-ok"):
                    e.render_candidate([str(src)], dict(name="Action Athlete", topic="Action Athlete",
                        ai=False, original=True, automusic=False, inspire=False, mode="montage",
                        length=4, pace="normal", sfx=False, captions=False, preview=False),
                        lambda m, **kw: msgs.append(str(m)), root / "w1")
            self.assertTrue(any("unverified identity" in m.lower() for m in msgs), msgs)

            # Strict mode (EDITOR_STRICT_ID=1): aborts with UserError before planning
            with patch.multiple(e, **common), patch.dict(e.AI, {"ok": False}), \
                 patch.dict(os.environ, {"EDITOR_STRICT_ID": "1", "EDITOR_SCENES": "off", "EDITOR_RIFE": "off"}):
                with self.assertRaisesRegex(e.UserError, "couldn't confirm"):
                    e.render_candidate([str(src)], dict(name="Action Athlete", topic="Action Athlete",
                        ai=False, original=True, automusic=False, inspire=False, mode="montage",
                        length=4, pace="normal", sfx=False, captions=False, preview=False),
                        None, root / "w2")

    def test_platforms_and_shortform_parse_opts(self):
        import editor_ai as e
        o_tt = e.parse_opts("LeBron James tiktok edit 15s")
        self.assertEqual(o_tt.get("format"), "vertical")
        self.assertEqual(o_tt.get("length"), 15)
        o_land = e.parse_opts("LeBron James landscape tiktok edit 15s")
        self.assertEqual(o_land.get("format"), "landscape")
        o_ig = e.parse_opts("Porsche 911 platforms:instagram 12s")
        self.assertEqual(o_ig.get("platforms"), "instagram")
        self.assertEqual(e._resolve_platforms("instagram"), ("instagram",))
        self.assertEqual(e._resolve_platforms("all"), ("tiktok", "instagram", "youtube"))

    def test_gather_footage_platforms_all_ingests_tiktok_and_instagram_raw_and_edit_dna(self):
        import editor_ai as e
        from contextlib import ExitStack
        seen_ids = []
        seen_deadlines = []

        def fake_search(q, n, site, *, deadline=None):
            seen_deadlines.append((site, deadline))
            if site == "tiktok":
                return [dict(id="tiktok:7123456789012345678", platform="tiktok", site="tiktok",
                             url="https://www.tiktok.com/@creator/video/7123456789012345678",
                             title="Ava Star raw clip #velocityedit", channel="creator",
                             duration=14.0, views=500_000, likes=70_000, is_vertical=True)]
            if site == "instagram":
                return [dict(id="instagram:Cx9AbCdEf12", platform="instagram", site="instagram",
                             url="https://www.instagram.com/reel/Cx9AbCdEf12/",
                             title="Ava Star reels highlight #darkaura", channel="igcreator",
                             duration=16.0, views=320_000, likes=45_000, is_vertical=True)]
            return [dict(id="ytvid000001", platform="youtube", site="yt",
                         title="Ava Star interview", channel="ytchan", duration=60.0, views=100_000)]

        def fake_screen(cands, name, ref, progress, limit):
            for x in cands:
                seen_ids.append(x["id"])
                x.update(R=0.9, Q=1.0, cls="highly relevant", why=["candidate"], qwhy=["res"],
                         dhash=None, meta={"max_h": 1080})
            return list(cands)[:limit]

        def fake_download(picks, dest, name, per_video, clip_len, progress, done_ids, *, deadline=None):
            out = []
            for x in picks:
                done_ids.add(x["id"])
                p = Path(dest) / f"{x['id'].replace(':', '_')}.mp4"
                p.write_bytes(b"placeholder")
                out.append((str(p), {"vid": x["id"], "platform": x.get("platform"), "title": x["title"], "duration": 8.0}))
            return out

        def fake_review(rows, *args, **kwargs):
            return [dict(vid=m["vid"], sha256=f"{i:064x}", duration=8.0, identity="verified",
                         quality="verified", relevance="verified", windows=[{"start": 0.0, "end": 8.0}])
                    for i, (_, m) in enumerate(rows)]

        outcome = {}
        with tempfile.TemporaryDirectory() as td, ExitStack() as stack:
            stack.enter_context(patch.object(e, "acquisition_subject_context", return_value={"facts": [], "aliases": []}))
            stack.enter_context(patch.object(e, "wikidata_is_human", return_value=False))
            stack.enter_context(patch.object(e, "person_locale", return_value={"langs": [], "names": []}))
            stack.enter_context(patch.object(e, "_search", side_effect=fake_search))
            stack.enter_context(patch.object(e, "_ytdlp", return_value=[]))
            stack.enter_context(patch.object(e, "sh", return_value=Mock(stdout=b"{}")))
            stack.enter_context(patch.object(e, "prescreen", side_effect=fake_screen))
            stack.enter_context(patch.object(e, "_download_moments", side_effect=fake_download))
            stack.enter_context(patch.object(e, "review_acquired_footage", side_effect=fake_review))
            stack.enter_context(patch.object(e, "acquisition_receipt", create=True, return_value=None))
            got = e.gather_footage("Ava Star", td, n_videos=6, target_length=12,
                                   platforms="all", target_vertical=True, outcome=outcome)
        self.assertIn("tiktok:7123456789012345678", seen_ids)
        self.assertIn("instagram:Cx9AbCdEf12", seen_ids)
        self.assertTrue(any(site == "tiktok" and dl is not None for site, dl in seen_deadlines))
        self.assertTrue(any(site == "instagram" and dl is not None for site, dl in seen_deadlines))
        self.assertIn("edit_dna", outcome)
        self.assertGreaterEqual(outcome["edit_dna"]["sample_count"], 2)
        self.assertEqual(outcome["platform_status"].get("tiktok"), "ok")
        self.assertEqual(outcome["platform_status"].get("instagram"), "ok")
        self.assertGreaterEqual(len(got), 2)


class FullPipelineIntegrationE2ETests(unittest.TestCase):
    def test_song_vibe_changes_director_blueprint_for_same_subject(self):
        """Same subject with slowed emotional piano vs 150 BPM phonk chooses
        different AI Director blueprints and enforces FX restraint."""
        from studio import director, sections, score, social_sources

        refs = [
            {"id": "tiktok:111", "platform": "tiktok", "views": 1_200_000, "likes": 180_000,
             "title": "Messi edit #velocityedit #footballedit", "duration": 14, "is_vertical": True},
            {"id": "instagram:abc", "platform": "instagram", "views": 800_000, "likes": 110_000,
             "title": "Messi cinematic tribute #cinematicedit", "duration": 18, "is_vertical": True},
        ]
        dna = social_sources.extract_edit_dna(refs)
        orch = director.AIDirectorOrchestrator(ask=None)
        ref_dna = orch.synthesize_reference_blueprint(references=refs, edit_dna=dna)

        slow_track = score.generate_starter_track("cinematic_emotional", duration_s=10.0, bpm=82.0, seed=1)
        phonk_track = score.generate_starter_track("hard_phonk", duration_s=10.0, bpm=150.0, seed=2)
        vibe_slow = sections.classify_song_vibe(slow_track, title="Slowed Emotional Piano", tags=["piano", "sad"])
        vibe_phonk = sections.classify_song_vibe(phonk_track, title="Aggressive Drift Phonk", tags=["phonk", "hard"])

        plan_slow = orch.direct_master_plan(
            "Lionel Messi", "football", vibe_slow, ref_dna,
            {"clips": 3, "total_s": 18.0, "avg_motion": 3.0, "speech_ratio": 0.0},
            brief="Messi edit", song_title="Slowed Emotional Piano",
        )
        plan_phonk = orch.direct_master_plan(
            "Lionel Messi", "football", vibe_phonk, ref_dna,
            {"clips": 3, "total_s": 18.0, "avg_motion": 4.5, "speech_ratio": 0.0},
            brief="Messi edit", song_title="Aggressive Drift Phonk",
        )
        # Open-ended continuous synthesis: slowed emotional piano vs 150 BPM phonk
        # must adapt pacing/energy/restraint dynamically for the exact same subject.
        self.assertGreater(
            plan_slow["blueprint"]["shot_duration_curve"]["drop"],
            plan_phonk["blueprint"]["shot_duration_curve"]["drop"],
        )
        self.assertGreaterEqual(plan_slow["restraint_budget"]["clean_cut_ratio"], 0.55)
        self.assertGreaterEqual(plan_phonk["restraint_budget"]["clean_cut_ratio"], 0.55)
        self.assertTrue(plan_slow["style_decision_summary"])
        self.assertTrue(plan_phonk["style_decision_summary"])

    def test_full_end_to_end_render_with_starter_audio_fx_director_and_ffprobe(self):
        """Real end-to-end FFmpeg MP4 render exercising:
        multi-clip synthetic inputs -> empty music-library starter beat fallback
        -> song_vibe classification -> 4-stage AI Director Brain & restraint budget
        -> GPU/CPU fx_engine grading, velocity ramps & transitions
        -> sound_design SFX & -14 LUFS mastering -> real H.264/AAC MP4
        -> independent ffprobe + ffmpeg ebur128 loudness verification."""
        import editor_ai as e
        from studio import social_sources

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_lib = root / "empty-music-library"
            empty_lib.mkdir()
            clip1 = root / "clip_a.mp4"
            clip2 = root / "clip_b.mp4"
            _make_synthetic_clip(clip1, w=480, h=270, fps=30, duration_s=5.0, seed=1)
            _make_synthetic_clip(clip2, w=480, h=270, fps=30, duration_s=5.0, seed=2)

            ref_cands = [
                {"id": "tiktok:999001", "platform": "tiktok", "views": 2_500_000, "likes": 340_000,
                 "title": "Porsche 911 velocity edit #caredit #velocity", "duration": 12, "is_vertical": True},
                {"id": "instagram:car911", "platform": "instagram", "views": 950_000, "likes": 120_000,
                 "title": "Porsche night drive #darkaura", "duration": 15, "is_vertical": True},
            ]
            edit_dna = social_sources.extract_edit_dna(ref_cands)

            out_mp4 = root / "final_e2e.mp4"
            wd = root / "work"
            wd.mkdir()

            with patch.multiple(
                    e,
                    W=360, H=640, FPS=30, _ENC="libx264", AI_MODE="off",
                    CACHE=root, DATA=root, OUT_DIR=root,
                    FORMATS={"landscape": (640, 360), "vertical": (360, 640)},
                    face_detector=Mock(return_value=None),
                    person_segmenter=Mock(return_value=None),
                    person_size=Mock(return_value=None),
                    vision_describe=Mock(return_value=None),
                    aesthetic_scores=Mock(return_value=None),
                    transcribe=Mock(return_value=([], [], None)),
                    review_edit=Mock(return_value={}),
                    enforce_identity=Mock(),
                    WATERMARK="",
                ), \
                patch.dict(e.AI, {"ok": False}), \
                patch.dict(e.AUDIO_EXTRAS, {"sfx": False, "bed": False}), \
                patch.dict(os.environ, {
                    "EDITOR_MUSIC_LIBRARY": str(empty_lib),
                    "EDITOR_SCENES": "off",
                    "EDITOR_RIFE": "off",
                    "EDITOR_REPAIR": "0",
                    "EDITOR_NO_STARTER_BEAT": "0",
                }):
                res = e.render_candidate(
                    [str(clip1), str(clip2)],
                    dict(
                        topic="Porsche 911",
                        _music_brief="Porsche 911 dark velocity edit 6s vertical sfx",
                        _edit_dna=edit_dna,
                        ai=False,
                        original=False,
                        automusic=True,
                        inspire=False,
                        mode="montage",
                        format="vertical",
                        length=6,
                        pace="fast",
                        sfx=True,
                        captions=False,
                        preview=False,
                    ),
                    None,
                    wd,
                    seed=42,
                    meta_title="Porsche 911",
                    out_path=out_mp4,
                )

            # 1. Verify result metadata from integrated pipeline
            self.assertTrue(out_mp4.is_file())
            self.assertGreater(out_mp4.stat().st_size, 20_000)
            self.assertTrue(res["music"], "Starter soundtrack fallback should provide non-silent music")
            self.assertIsNotNone(res.get("sound"))
            self.assertTrue(res["sound"].get("generated"))
            self.assertIn("generated starter beat", res["sound"].get("source", ""))
            self.assertTrue(res.get("blueprint"), "AI Director blueprint must be recorded")
            self.assertTrue(res.get("style_decision"), "Style decision summary must be recorded")
            self.assertIsInstance(res.get("director_critique"), dict)
            self.assertGreater(res["director_critique"]["overall_score"], 0)
            self.assertIsInstance(res.get("restraint_report"), dict)

            # 2. Independently probe rendered MP4 streams with ffprobe
            probe = json.loads(subprocess.check_output([
                e.FFPROBE, "-v", "error",
                "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
                "-show_entries", "format=duration",
                "-of", "json", str(out_mp4),
            ]))
            streams = {s["codec_type"]: s for s in probe["streams"]}
            self.assertIn("video", streams)
            self.assertIn("audio", streams)
            v = streams["video"]
            a = streams["audio"]
            self.assertEqual(v["codec_name"], "h264")
            self.assertEqual((v["width"], v["height"]), (360, 640))
            self.assertEqual(v["r_frame_rate"], "30/1")
            self.assertEqual(a["codec_name"], "aac")
            self.assertEqual(int(a["sample_rate"]), 48000)
            self.assertEqual(int(a["channels"]), 2)
            dur = float(probe["format"]["duration"])
            self.assertGreaterEqual(dur, 4.5)
            self.assertLessEqual(dur, 7.5)

            # 3. Verify non-silent broadcast loudness via ffmpeg ebur128
            ebur = subprocess.run(
                [e.FFMPEG, "-nostdin", "-i", str(out_mp4), "-vn",
                 "-af", "ebur128=peak=true", "-f", "null", "-"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(ebur.returncode, 0, ebur.stderr)
            m_lufs = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", ebur.stderr)
            self.assertTrue(m_lufs, f"Missing LUFS reading in ffmpeg stderr:\n{ebur.stderr[-500:]}")
            integrated_lufs = float(m_lufs[-1])
            self.assertGreater(integrated_lufs, -22.0, f"Output audio too quiet/silent: {integrated_lufs} LUFS")
            self.assertLess(integrated_lufs, -9.0, f"Output audio over-compressed/clipped: {integrated_lufs} LUFS")

            # 4. Verify decoded frames are non-black and visually changing (no freeze)
            cap = cv2.VideoCapture(str(out_mp4))
            try:
                frames = []
                while True:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    frames.append(fr)
            finally:
                cap.release()
            self.assertGreaterEqual(len(frames), 120)
            mean_luma = float(np.mean([fr.mean() for fr in frames[::10]]))
            self.assertGreater(mean_luma, 15.0, "Rendered frames appear black")
            diffs = [float(np.abs(frames[k].astype(np.float32) - frames[k - 5].astype(np.float32)).mean())
                     for k in range(5, len(frames), 10)]
            self.assertGreater(float(np.median(diffs)), 0.5, "Rendered frames appear frozen")

    def test_trending_song_wins_over_starter_and_telegram_ux_menu_callbacks(self):
        """Verify Priority 1 trending TikTok/IG/YT song research renders with the real
        fetched track (not starter beat), custom open-ended style genome synthesizes
        freely, and /menu + ux: inline callbacks work cleanly."""
        import editor_ai as e
        from studio import score, social_sources, picker
        import queue as _q

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_lib = root / "empty-lib"
            empty_lib.mkdir()
            clip = root / "clip.mp4"
            _make_synthetic_clip(clip, w=320, h=180, fps=30, duration_s=5.0, seed=7)
            trending_wav = root / "fetched_trending.wav"
            real_song = score.generate_starter_track("velocity_flow", duration_s=10.0, bpm=136.0, seed=99)
            e.write_wav(trending_wav, real_song["audio"])

            edit_dna = social_sources.extract_edit_dna([
                {"id": "tiktok:8881", "platform": "tiktok", "views": 3_000_000, "likes": 420_000,
                 "title": "Subject opium edit #opium #velocityedit", "song": "Playboi Carti - Sky",
                 "duration": 14, "is_vertical": True},
                {"id": "instagram:8882", "platform": "instagram", "views": 1_500_000, "likes": 210_000,
                 "title": "Subject edit #opium", "song": "Playboi Carti - Sky",
                 "duration": 15, "is_vertical": True},
            ])

            fetched = []
            def fake_fetch(cand, cache_dir, **_kw):
                fetched.append(cand["title"])
                return trending_wav

            out_mp4 = root / "trending_e2e.mp4"
            with patch.multiple(
                    e, W=320, H=180, FPS=30, _ENC="libx264", AI_MODE="off",
                    CACHE=root, DATA=root, OUT_DIR=root,
                    FORMATS={"landscape": (320, 180), "vertical": (180, 320)},
                    face_detector=Mock(return_value=None), person_segmenter=Mock(return_value=None),
                    person_size=Mock(return_value=None), vision_describe=Mock(return_value=None),
                    aesthetic_scores=Mock(return_value=None), transcribe=Mock(return_value=([], [], None)),
                    find_inspiration=Mock(return_value={"edit_dna": edit_dna, "top_performers": edit_dna["top_performers"], "songs": [], "reference_profiles": []}),
                    review_edit=Mock(return_value={}), enforce_identity=Mock(), WATERMARK="",
                ), \
                patch.dict(e.AI, {"ok": False}), \
                patch.dict(os.environ, {"EDITOR_MUSIC_LIBRARY": str(empty_lib), "EDITOR_SCENES": "off",
                                        "EDITOR_RIFE": "off", "EDITOR_REPAIR": "0", "EDITOR_ONLINE_MUSIC": "1"}):
                res = e.render_candidate(
                    [str(clip)],
                    dict(topic="Subject", _music_brief="Subject opium edit 5s",
                         _fetch_trending_fn=fake_fetch, ai=False, original=False,
                         automusic=True, inspire=True, mode="montage", format="landscape",
                         length=5, pace="fast", sfx=False, captions=False, preview=False),
                    None, root / "w_trend", seed=5, meta_title="Subject", out_path=out_mp4,
                )
            self.assertTrue(out_mp4.is_file())
            self.assertTrue(fetched, "Trending song fetcher should have been called")
            self.assertEqual(res["sound"]["source"], picker.TRENDING_AUDIO_SOURCE)
            self.assertFalse(res["sound"].get("generated", False))
            self.assertIn("Playboi Carti", res["sound"]["title"])
            self.assertIn("opium", str(res.get("blueprint", "")).lower())

            # Telegram /menu, /queue, and ux: inline callbacks
            bot = e.Bot.__new__(e.Bot)
            bot.cfg = {"owner": 1, "chats": {}}
            bot.allowed = set()
            bot.pair_code = None
            bot.jobs = _q.Queue()
            bot.current = None
            bot.pending_opts = {}
            bot.journal = e.JobJournal(root / "jobs.sqlite3")
            bot.send = Mock(return_value={"message_id": 10})
            bot.call = Mock(return_value={"message_id": 11})
            bot.command_addressed_here = lambda *_: True
            with patch.object(e, "save_cfg"):
                c = bot.chat_cfg(1)
                bot.command(1, c, "/menu")
                self.assertTrue(any(call.args and call.args[0] == "sendMessage" for call in bot.call.call_args_list))
                bot.command(1, c, "/queue")
                bot.on_button({"id": "cb1", "data": "ux:format:vertical", "from": {"id": 1},
                               "message": {"chat": {"id": 1}, "message_id": 11}})
                self.assertEqual(c["format"], "vertical")
                bot.on_button({"id": "cb2", "data": "ux:music:library", "from": {"id": 1},
                               "message": {"chat": {"id": 1}, "message_id": 11}})
                self.assertEqual(c.get("music_mode"), "library")


if __name__ == "__main__":
    unittest.main()
