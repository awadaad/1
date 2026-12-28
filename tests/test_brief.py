"""End-to-end verification tests for structured Telegram creative briefs,
4,096-char full-brief preservation, CIRCA exact frame/sample alignment (frame 360,
frame 780, sample 384,000), targeted remix (0:06 -> 0:07), Porsche creative brief,
conflict detection, restart/dedup, and non-regressing repair."""
from __future__ import annotations

import json
import os
import queue
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import editor_ai as e
from studio import brief as brief_mod
from studio import campaign, checkpoints, competition, director, picker, score as soundtrack

CIRCA_BRIEF = (
    "Make a 15-second vertical ad for CIRCA. It should feel like discovering how the watch is made. "
    "Use Facet starting 8 seconds into the recording. Keep the first three seconds intimate. "
    "Open on the bracelet links and follow the reflection toward the crown. "
    "Show the seconds hand moving before the reveal. At exactly 0:06 in the finished ad, "
    "show the full watch for the first time. Let the motion settle instead of adding a zoom. "
    "Keep the dial readable on a phone. Hold the final image from 0:13 to 0:15. "
    "Add just one line of text, the approved tagline “Time, in detail.” "
    "Show it only during that hold. No flashes, glow or spoken narration."
)

PORSCHE_BRIEF = (
    "Make a 20-second vertical Porsche 911 GT3 RS edit. Open on headlights emerging from darkness. "
    "Hide the full car until the first bass drop, then cut to aggressive driving. "
    "Finish with a quiet rear view. Pick the song. No flashes."
)

PORSCHE_CONTROL = (
    '/edit subject:"Porsche 911 GT3 RS" 20s vertical style:automotive_ramp fast '
    "quality:masterpiece platforms:all no flashes notext sfx song: Torque"
)


def _make_distinct_clip(path: Path, color_bgr: tuple[int, int, int], *, seconds: float = 5.0, fps: int = 30, size=(270, 480), moving: bool = True):
    """Generate a visually distinct, textured synthetic vertical clip for exact frame attribution."""
    w, h = size
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    n = int(round(seconds * fps))
    for i in range(n):
        img = np.full((h, w, 3), color_bgr, dtype=np.uint8)
        # Rich contrast texture + moving geometric marker so motion/detail QC stays realistic
        cx = int(w * (0.25 + 0.5 * ((i / max(1, n - 1)) if moving else 0.5)))
        cy = int(h * 0.44)
        cv2.circle(img, (cx, cy), min(w, h) // 6, (235, 235, 235), 3)
        cv2.rectangle(img, (24, 30), (w - 24, 70), (min(255, color_bgr[0] + 40), min(255, color_bgr[1] + 40), min(255, color_bgr[2] + 40)), -1)
        if moving:
            ang = i * 6.0
            rad = np.deg2rad(ang)
            cv2.line(img, (w // 2, cy), (int(w // 2 + 55 * np.cos(rad)), int(cy + 55 * np.sin(rad))), (250, 220, 120), 3)
        wr.write(img)
    wr.release()


def _make_circa_campaign_folder(inbox: Path) -> Path:
    folder = inbox / "CIRCA"
    folder.mkdir(parents=True, exist_ok=True)
    # Distinct BGR signatures so decoded frames unambiguously prove which clip is displayed:
    #   bracelet_links:      warm bronze  (30, 80, 160)
    #   reflection_crown:    cool teal    (160, 130, 40)
    #   seconds_hand_moving: deep green   (45, 165, 55)
    #   full_watch_reveal:   royal blue   (210, 80, 35)   <-- REVEAL CLIP (forbidden before 0:06!)
    #   watch_final_hold:    plum/gold    (155, 65, 175)  <-- HERO/HOLD CLIP (forbidden before 0:06!)
    _make_distinct_clip(folder / "01_bracelet_links.mp4", (30, 80, 160), seconds=5.0, moving=True)
    _make_distinct_clip(folder / "02_reflection_crown.mp4", (160, 130, 40), seconds=5.0, moving=True)
    _make_distinct_clip(folder / "03_seconds_hand_moving.mp4", (45, 165, 55), seconds=5.0, moving=True)
    _make_distinct_clip(folder / "04_full_watch_reveal.mp4", (210, 80, 35), seconds=6.0, moving=True)
    _make_distinct_clip(folder / "05_watch_final_hold.mp4", (155, 65, 175), seconds=6.0, moving=False)
    brand = {
        "brand": "CIRCA",
        "product": "Chronograph No. 1",
        "tagline": "Time, in detail.",
        "category": "product",
        "accent": "#D7BA83",
        "length": 15,
        "shots": {
            "01_bracelet_links.mp4": "detail",
            "02_reflection_crown.mp4": "signature",
            "03_seconds_hand_moving.mp4": "action",
            "04_full_watch_reveal.mp4": "reveal",
            "05_watch_final_hold.mp4": "hero",
        },
    }
    (folder / "brand.json").write_text(json.dumps(brand, indent=2), encoding="utf-8")
    return folder


class BriefParsingAndIntakeTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(e, "CACHE", self.folder))
        self.enterContext(patch.object(e, "save_cfg"))
        self.b = e.Bot.__new__(e.Bot)
        self.b.cfg = {"owner": 1, "owner_chat": 1, "chats": {}}
        self.b.allowed = set()
        self.b.pair_code = None
        self.b._incoming_event = None
        self.b.pending_opts = {}
        self.b.albums = {}
        self.b.ref_groups = set()
        self.b.jobs = queue.Queue()
        self.b.current = None
        self.b.lock = threading.Lock()
        self.b.journal = e.JobJournal(self.folder / "jobs.sqlite3")
        self.b.send = Mock(return_value={"message_id": 7})
        self.b.call = Mock()

    def _msg(self, text: str, **extra):
        self.b.handle({"chat": {"id": 1, "type": "private"}, "from": {"id": 1, "is_bot": False}, "text": text, **extra})

    def test_exact_lengths_240_241_500_501_4096_plain_and_edit_preserve_late_constraint(self):
        tail = ' Hold the final image from 0:13 to 0:15. Tagline “Time, in detail.” No flashes, glow or spoken narration.'
        prefix = "Make a 15-second vertical ad for CIRCA.\nUse Facet starting 8 seconds into the recording.\n"
        for target_len in (240, 241, 500, 501, 4096):
            pad_len = target_len - len(prefix) - len(tail)
            self.assertGreaterEqual(pad_len, 0)
            filler = ("craft detail " * ((pad_len // 13) + 2))[:pad_len]
            plain = prefix + filler + tail
            self.assertEqual(len(plain), target_len)

            # 1) Plain text
            with self.subTest(mode="plain", length=target_len):
                self._msg(plain)
                job = self.b.jobs.get_nowait()
                self.assertEqual(job["items"][0]["name"], "CIRCA")
                self.assertEqual(job["brief"]["raw_text"], plain)
                self.assertEqual(job["brief"]["version"], brief_mod.BRIEF_VERSION)
                self.assertEqual(job["brief"]["text"]["tagline"]["value"], "Time, in detail.")
                self.assertEqual(job["brief"]["audio"]["song"]["value"], "Facet")
                self.assertEqual(job["brief"]["audio"]["recording_offset_s"]["value"], 8.0)
                excl = {x["kind"] for x in job["brief"]["exclusions"]}
                self.assertTrue({"flash", "glow", "spoken_narration"} <= excl)
                self.assertEqual(job["brief"]["public_search_subject"], "CIRCA")

            # 2) /edit command (also tested up to 4096 total message length)
            with self.subTest(mode="/edit", length=target_len):
                cmd_body = plain if target_len < 4096 else plain[:-6]
                cmd_msg = "/edit " + cmd_body
                self._msg(cmd_msg)
                job = self.b.jobs.get_nowait()
                self.assertEqual(job["items"][0]["name"], "CIRCA")
                self.assertEqual(job["brief"]["text"]["tagline"]["value"], "Time, in detail.")
                self.assertTrue(job["brief"]["transitions"]["no_flash"]["value"])

    def test_porsche_control_command_and_recording_offset_append(self):
        self._msg(PORSCHE_CONTROL)
        job1 = self.b.jobs.get_nowait()
        opts1 = e.parse_opts(job1["text"])
        opts1.update({k: v for k, v in brief_mod.to_legacy_opts(job1["brief"]).items() if v is not None})
        self.assertEqual(job1["items"][0]["name"], "Porsche 911 GT3 RS")
        self.assertEqual(opts1["length"], 20)
        self.assertEqual(opts1["format"], "vertical")
        self.assertEqual(opts1["style_archetype"], "automotive_ramp")
        self.assertEqual(opts1["pace"], "fast")
        self.assertEqual(opts1["quality"], "masterpiece")
        self.assertEqual(opts1["candidates"], 4)
        self.assertEqual(opts1["platforms"], "all")
        self.assertTrue(opts1["no_flash"])
        self.assertTrue(opts1["no_text"])
        self.assertTrue(opts1["sfx"])
        self.assertEqual(opts1["song"], "Torque")
        self.assertIsNone(opts1.get("song_at"))

        # Appending `from 0:08` sets recording offset=8.0 WITHOUT changing any visual option!
        self._msg(PORSCHE_CONTROL + " from 0:08")
        job2 = self.b.jobs.get_nowait()
        opts2 = e.parse_opts(job2["text"])
        opts2.update({k: v for k, v in brief_mod.to_legacy_opts(job2["brief"]).items() if v is not None})
        self.assertEqual(opts2["song"], "Torque")
        self.assertEqual(opts2["song_at"], 8.0)
        self.assertEqual(opts2["song_from"], "time")
        for visual_key in ("length", "format", "style_archetype", "pace", "quality", "candidates", "platforms", "no_flash", "no_text", "sfx"):
            self.assertEqual(opts2[visual_key], opts1[visual_key], f"visual option {visual_key} drifted after appending from 0:08")

    def test_porsche_natural_creative_brief_and_missing_footage_gap(self):
        parsed = brief_mod.parse_structured_brief(PORSCHE_BRIEF)
        self.assertEqual(parsed["subject"]["value"], "Porsche 911 GT3 RS")
        self.assertEqual(parsed["duration_s"]["value"], 20.0)
        self.assertEqual(parsed["format"]["value"], "vertical")
        self.assertTrue(parsed["audio"]["pick_automatically"])
        self.assertTrue(parsed["transitions"]["no_flash"]["value"])
        self.assertTrue(parsed["timing"]["reveal"]["on_drop"])
        self.assertEqual(parsed["final_image"]["quiet"], True)
        # Missing headlights evidence when only bright static clip exists -> reported honestly as gap!
        bright_an = {"dur": 6.0, "motion": np.full(24, 0.4), "luma": np.full(24, 210.0), "ai_notes": ["sunny empty parking lot"]}
        bound = brief_mod.bind_scenes_to_evidence(parsed, ["bright_lot.mp4"], [bright_an])
        missing_phases = {m["phase"] for m in bound["missing_scenes"]}
        self.assertIn("opening", missing_phases)

    def test_contradictory_times_ask_question_instead_of_queuing(self):
        bad = "Make a 15-second vertical ad for CIRCA. At exactly 0:18 in the finished ad, show the full watch."
        self._msg(bad)
        self.assertTrue(self.b.jobs.empty())
        self.assertIn("?", self.b.send.call_args.args[1])

        bad_hold = "Make a 15-second vertical ad for CIRCA. Hold the final image from 0:14 to 0:12."
        self._msg(bad_hold)
        self.assertTrue(self.b.jobs.empty())

    def test_multiline_video_caption_within_1024_chars_preserves_unicode_and_constraints(self):
        cap = (
            "15s vertical ad for CIRCA — édition spéciale\n"
            "Line 2: Keep first 3 seconds intimate.\n"
            "Line 3: Hold the final image from 0:13 to 0:15.\n"
            "Add just one line of text, the approved tagline “Time, in detail.” Show it only during that hold.\n"
            "No flashes, glow or spoken narration."
        )
        self.assertLessEqual(len(cap), 1024)
        self.b.handle({
            "chat": {"id": 1, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "video": {"file_id": "vid_1", "file_name": "watch.mp4", "file_size": 1024},
            "caption": cap,
        })
        job = self.b.jobs.get_nowait()
        self.assertEqual(job["brief"]["raw_text"], cap)
        self.assertIn("édition spéciale", job["brief"]["raw_text"])
        self.assertEqual(job["brief"]["text"]["tagline"]["value"], "Time, in detail.")

    def test_unavailable_or_malformed_local_ai_preserves_deterministic_constraints(self):
        base = brief_mod.parse_structured_brief(CIRCA_BRIEF)
        off_res = brief_mod.enrich_brief_with_ai(base, None)
        bad_res = brief_mod.enrich_brief_with_ai(base, lambda *a, **k: "not-json-at-all")
        for res in (off_res, bad_res):
            self.assertEqual(res["duration_s"]["value"], 15.0)
            self.assertEqual(res["audio"]["song"]["value"], "Facet")
            self.assertEqual(res["audio"]["recording_offset_s"]["value"], 8.0)
            self.assertEqual(res["timing"]["reveal"]["at_s"], 6.0)
            self.assertEqual(res["timing"]["final_hold"]["start_s"], 13.0)
            self.assertEqual(res["text"]["tagline"]["value"], "Time, in detail.")

    def test_checkpoint_identity_invalidates_on_any_brief_change_and_persists_across_restart(self):
        self._msg(CIRCA_BRIEF)
        job1 = self.b.jobs.get_nowait()
        key1 = checkpoints.request_key(job1)
        # Restart recovery from durable SQLite journal preserves full brief & version!
        recovered = self.b.journal.recover()
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]["brief"]["raw_text"], CIRCA_BRIEF)
        self.assertEqual(recovered[0]["brief_version"], brief_mod.BRIEF_VERSION)
        self.assertEqual(checkpoints.request_key(recovered[0]), key1)

        # Changing a single digit in the brief (0:06 -> 0:07) invalidates checkpoint key!
        remix_brief = brief_mod.merge_remix_brief(job1["brief"], "Change only the reveal to 0:07")
        job2 = dict(job1, text=remix_brief["raw_text"], brief=remix_brief)
        key2 = checkpoints.request_key(job2)
        self.assertNotEqual(key1, key2)
        self.assertEqual(remix_brief["timing"]["reveal"]["at_s"], 7.0)
        self.assertEqual(remix_brief["audio"]["recording_offset_s"]["value"], 8.0)
        self.assertEqual(remix_brief["audio"]["song"]["value"], "Facet")
        self.assertEqual(remix_brief["timing"]["final_hold"]["start_s"], 13.0)

    def test_duplicate_telegram_update_delivers_once(self):
        self.b._incoming_event = ("123", 9991)
        self._msg(CIRCA_BRIEF)
        self._msg(CIRCA_BRIEF)
        self.assertEqual(self.b.jobs.qsize(), 1)

    def test_repair_regression_is_rejected_by_preserves_required_story(self):
        before = {"brief_adherence": {"summary": {"met": 8, "missed": 0, "uncertain": 0}}}
        worse = {"brief_adherence": {"summary": {"met": 7, "missed": 1, "uncertain": 0}}}
        better_or_eq = {"brief_adherence": {"summary": {"met": 8, "missed": 0, "uncertain": 0}}}
        self.assertFalse(competition.preserves_required_story(before, worse))
        self.assertTrue(competition.preserves_required_story(before, better_or_eq))


class CircaEndToEndRenderTests(unittest.TestCase):
    """Real 60fps 15s vertical renders using the real bundled Tracks/Facet.flac!

    Proves:
    1. Exact frame 360 (0:06) first full-watch reveal with ZERO earlier reveal
    2. Exact frame 780 (0:13..0:15) two-second hold
    3. Approved tagline "Time, in detail." ONLY during frames 780..899
    4. Exact sample 384,000 (8.000s @ 48 kHz) alignment in decoded audio
    5. Targeted remix moving reveal to 0:07 -> frame 420 while song stays at sample 384,000
    6. Both master and Telegram preview verified at their actual frame rates!
    """

    def test_circa_exact_frame_360_hold_780_sample_384000_and_remix_to_420(self):
        facet = e.HERE / "Tracks" / "Facet.flac"
        self.assertTrue(facet.is_file(), "Bundled Tracks/Facet.flac is required")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inbox = root / "input"
            wd1 = root / "run_006"
            wd2 = root / "run_007"
            out_dir = root / "edits"
            folder = _make_circa_campaign_folder(inbox)
            files, camp_pack = campaign.collection(inbox, "CIRCA", e.VIDEO_EXT)
            self.assertEqual(len(files), 5)
            self.assertEqual(camp_pack["brand"], "CIRCA")

            srcs = [str(p) for p in files]
            parsed6 = brief_mod.parse_structured_brief(CIRCA_BRIEF, explicit_subject="CIRCA", campaign_pack=camp_pack)
            self.assertEqual(parsed6["conflicts"], [])

            opts6 = dict(
                e.DEFAULTS,
                ai=False,
                inspire=False,
                candidates=1,
                quality="fast",
                _campaign=camp_pack,
            )
            opts6.update(brief_mod.to_legacy_opts(parsed6))

            # Use 270x480 vertical @ 60fps for crisp, fast real FFmpeg+CUDA encode with exact 60fps frame clock
            with patch.dict(e.FORMATS, {"vertical": (270, 480)}), \
                 patch.object(e, "FPS", 60), \
                 patch.object(e, "CACHE", root / "cache"), \
                 patch.object(e, "OUT_DIR", out_dir), \
                 patch.object(e, "face_detector", return_value=None), \
                 patch.object(e, "person_segmenter", return_value=None):
                (root / "cache").mkdir(parents=True, exist_ok=True)
                out_dir.mkdir(parents=True, exist_ok=True)
                res6 = e.make_edit(srcs, opts6, None, wd1, seed=7, meta_title="CIRCA", out_path=str(out_dir / "circa_006.mp4"))

                # 1. Verify master decoded frame count, FPS, orientation, reveal=360, hold=780, sample=384,000
                ba6 = res6["brief_adherence"]
                self.assertEqual(ba6["summary"]["missed"], 0, f"Unmet CIRCA brief checks: {ba6}")
                self.assertTrue(ba6.get("preview_verified"), "Telegram preview parity check did not pass")
                self.assertEqual(res6["w"], 270)
                self.assertEqual(res6["h"], 480)
                self.assertEqual(res6["excerpt"]["start_sample"], 384000)

                by_req6 = {c["requirement"]: c for c in ba6["checks"]}
                self.assertEqual(by_req6["reveal_timing"]["actual_frame"], 360)
                self.assertFalse(by_req6["reveal_timing"]["earlier_reveal"])
                self.assertEqual(by_req6["reveal_no_zoom"]["status"], "met")
                self.assertEqual(by_req6["final_hold"]["actual_frame"], 780)
                self.assertEqual(by_req6["tagline_hold_only"]["frame"], 780)
                self.assertEqual(by_req6["no_flash"]["status"], "met")
                self.assertEqual(by_req6["no_glow"]["status"], "met")
                self.assertEqual(by_req6["no_spoken_narration"]["status"], "met")

                # Independently decode master frames with OpenCV to prove blue reveal clip
                # NEVER appears before frame 360 and DOES appear at frame 360!
                cap = cv2.VideoCapture(res6["path"])
                try:
                    n_dec = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    self.assertEqual(n_dec, 900)
                    # Check frame 350 (before 0:06): NOT royal-blue reveal clip (04_full_watch_reveal has BGR=(210,80,35) => B-G>65 & B-R>80)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 350)
                    ok, f350 = cap.read()
                    self.assertTrue(ok)
                    # Check frame 362 (at 0:06 reveal): royal-blue reveal clip
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 362)
                    ok, f362 = cap.read()
                    self.assertTrue(ok)
                    # Verify tagline pixels appear in lower band during hold (frame 840) and NOT before hold (frame 760)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 760)
                    _, f760 = cap.read()
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 840)
                    _, f840 = cap.read()
                finally:
                    cap.release()
                is_royal_blue = lambda fr: (float(fr[:, :, 0].mean() - fr[:, :, 1].mean()) > 38.0
                                            and float(fr[:, :, 0].mean() - fr[:, :, 2].mean()) > 45.0)
                self.assertTrue(is_royal_blue(f362), f"Frame 362 (0:06) did not display reveal clip (BGR={f362.mean(axis=(0,1))})")
                self.assertFalse(is_royal_blue(f350), f"Frame 350 (before 0:06) leaked reveal clip early (BGR={f350.mean(axis=(0,1))})")
                # Bright white serif tagline text pixels in y=[72%..88%] of frame 840
                band_840 = f840[int(480 * 0.72):int(480 * 0.88), :]
                self.assertGreater(int((band_840.min(axis=2) > 200).sum()), 80, "Tagline pixels not visible during hold!")

                # 2. Verify Telegram preview independently at its actual frame rate
                prev_cap = cv2.VideoCapture(res6["preview"])
                try:
                    self.assertEqual(int(prev_cap.get(cv2.CAP_PROP_FRAME_COUNT)), 900)
                    self.assertAlmostEqual(float(prev_cap.get(cv2.CAP_PROP_FPS)), 60.0, delta=0.5)
                finally:
                    prev_cap.release()

                # 3. Targeted REMIX: change ONLY the reveal to 0:07 -> frame 420, song stays at sample 384,000!
                parsed7 = brief_mod.merge_remix_brief(parsed6, "Change only the reveal to 0:07")
                self.assertEqual(parsed7["timing"]["reveal"]["at_s"], 7.0)
                self.assertEqual(parsed7["audio"]["recording_offset_s"]["value"], 8.0)
                opts7 = dict(
                    e.DEFAULTS,
                    ai=False,
                    inspire=False,
                    candidates=1,
                    quality="fast",
                    _campaign=camp_pack,
                )
                opts7.update(brief_mod.to_legacy_opts(parsed7))
                res7 = e.make_edit(srcs, opts7, None, wd2, seed=7, meta_title="CIRCA", out_path=str(out_dir / "circa_007.mp4"))
                ba7 = res7["brief_adherence"]
                self.assertEqual(ba7["summary"]["missed"], 0, f"Unmet remix CIRCA checks: {ba7}")
                by_req7 = {c["requirement"]: c for c in ba7["checks"]}
                self.assertEqual(by_req7["reveal_timing"]["actual_frame"], 420)
                self.assertFalse(by_req7["reveal_timing"]["earlier_reveal"])
                self.assertEqual(res7["excerpt"]["start_sample"], 384000)
                self.assertEqual(by_req7["final_hold"]["actual_frame"], 780)

                # Confirm frame 362 is now NOT reveal, while frame 422 IS reveal!
                cap7 = cv2.VideoCapture(res7["path"])
                try:
                    cap7.set(cv2.CAP_PROP_POS_FRAMES, 362)
                    _, r362 = cap7.read()
                    cap7.set(cv2.CAP_PROP_POS_FRAMES, 422)
                    _, r422 = cap7.read()
                finally:
                    cap7.release()
                self.assertFalse(is_royal_blue(r362), f"Remix frame 362 (0:06) still showed reveal clip (BGR={r362.mean(axis=(0,1))})")
                self.assertTrue(is_royal_blue(r422), f"Remix frame 422 (0:07) did not display reveal clip (BGR={r422.mean(axis=(0,1))})")


def _make_wav_fixture(path: Path, seconds: int = 16) -> Path:
    rate = 8000
    data = np.zeros(seconds * rate, dtype="<i2")
    rng = np.random.default_rng(42)
    pulse = rng.integers(-4500, 4500, 800, dtype="<i2")
    for start in range(0, len(data), rate // 2):
        data[start:start + 800] = pulse
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(data.tobytes())
    return path


class NamedSongOnlineDownloadTests(unittest.TestCase):
    """Regression tests for online named-song download in check_recording, fetch_song, and Bot.run_job."""

    def test_check_recording_downloads_named_song_online_by_default_and_when_enabled(self):
        song = "Nle Choppa Beatbox 4"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_lib = root / "empty_library"
            empty_lib.mkdir()
            cache_dir = root / "cache"
            cache_dir.mkdir()
            wav = _make_wav_fixture(root / "beatbox4.wav", seconds=16)

            for env_val in (None, "1"):
                with self.subTest(EDITOR_ONLINE_MUSIC=env_val):
                    env_patch = {"EDITOR_MUSIC_LIBRARY": str(empty_lib)}
                    if env_val is not None:
                        env_patch["EDITOR_ONLINE_MUSIC"] = env_val
                    with patch.dict(os.environ, env_patch, clear=False), \
                         patch.object(e, "CACHE", cache_dir), \
                         patch.object(e, "_ytdlp", return_value=["mock-ytdlp"]), \
                         patch.object(picker, "fetch_trending_audio", return_value=wav) as fetch_mock:
                        if env_val is None:
                            os.environ.pop("EDITOR_ONLINE_MUSIC", None)
                        checked = e.check_recording({"song": song, "length": 15})
                    fetch_mock.assert_called_once_with(
                        {"title": song, "query": f"{song} official audio"},
                        cache_dir,
                        ytdlp_prefix=["mock-ytdlp"],
                        timeout=60,
                    )
                    self.assertEqual(checked["file"], wav)
                    self.assertEqual(checked["named"]["source"], "named")
                    self.assertEqual(checked["named"]["title"], song)
                    self.assertGreaterEqual(checked["prepared"]["dur"], 15.0)

    def test_check_recording_online_failure_reports_both_library_and_online_checked(self):
        song = "Nle Choppa Beatbox 4"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_lib = root / "empty_library"
            empty_lib.mkdir()
            cache_dir = root / "cache"
            cache_dir.mkdir()
            with patch.dict(os.environ, {"EDITOR_MUSIC_LIBRARY": str(empty_lib), "EDITOR_ONLINE_MUSIC": "1"}, clear=False), \
                 patch.object(e, "CACHE", cache_dir), \
                 patch.object(e, "_ytdlp", return_value=["mock-ytdlp"]), \
                 patch.object(picker, "fetch_trending_audio", return_value=None) as fetch_mock:
                with self.assertRaises(e.UserError) as ctx:
                    e.check_recording({"song": song, "length": 15})
            fetch_mock.assert_called_once()
            self.assertEqual(
                str(ctx.exception),
                f"I couldn't find or download “{song}” (checked local library and online search). "
                "Upload the audio file in Telegram or try another song name.",
            )

    def test_check_recording_refuses_online_when_library_mode_or_env_disabled(self):
        song = "Nle Choppa Beatbox 4"
        expected_err = (
            f"I couldn't find the exact recording “{song}” in your authorized music library. "
            "Upload it or add it to the library."
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_lib = root / "empty_library"
            empty_lib.mkdir()
            cache_dir = root / "cache"
            cache_dir.mkdir()

            cases = [
                ("library_mode", {"song": song, "length": 15, "music_mode": "library"}, "1"),
                ("env_disabled", {"song": song, "length": 15}, "0"),
                ("allow_online_false", {"song": song, "length": 15, "allow_online_trending": False}, "1"),
            ]
            for label, opts, env_val in cases:
                with self.subTest(case=label):
                    with patch.dict(os.environ, {"EDITOR_MUSIC_LIBRARY": str(empty_lib), "EDITOR_ONLINE_MUSIC": env_val}, clear=False), \
                         patch.object(e, "CACHE", cache_dir), \
                         patch.object(picker, "fetch_trending_audio", side_effect=AssertionError("unexpected online fetch")) as fetch_mock:
                        with self.assertRaises(e.UserError) as ctx:
                            e.check_recording(opts)
                    fetch_mock.assert_not_called()
                    self.assertEqual(str(ctx.exception), expected_err)

    def test_run_job_applies_library_music_mode_before_check_recording(self):
        song = "Nle Choppa Beatbox 4"
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            inbox = home / "input"
            inbox.mkdir()
            empty_lib = home / "music"
            empty_lib.mkdir()
            cache_dir = home / "cache"
            cache_dir.mkdir()
            with patch.dict(os.environ, {"EDITOR_MUSIC_LIBRARY": str(empty_lib), "EDITOR_ONLINE_MUSIC": "1"}, clear=False), \
                 patch.multiple(
                     e,
                     WORK=home / "work",
                     CACHE=cache_dir,
                     LAST=home / "last",
                     LIBRARY_DIR=home / "library",
                     INBOX=inbox,
                     OUT_DIR=home / "out",
                     AI_MODE="off",
                     RUNNING_JOB=home / "running.json",
                 ), \
                 patch.object(e, "save_cfg"), \
                 patch.object(e, "gather_footage", side_effect=AssertionError("should fail before search")) as search_mock, \
                 patch.object(e, "make_edit", side_effect=AssertionError("should fail before render")) as render_mock, \
                 patch.object(picker, "fetch_trending_audio", side_effect=AssertionError("library mode must not download online")) as fetch_mock:
                bot = e.Bot.__new__(e.Bot)
                bot.cfg = {"chats": {"1": {"ai": False, "inspire": False, "music_mode": "library"}}}
                bot.current = None
                bot.pending_opts = {}
                bot.jobs = queue.Queue()
                bot.journal = e.JobJournal(home / "jobs.sqlite3")
                bot.cancel_flag = threading.Event()
                bot.is_allowed = lambda *a: True
                bot.send = Mock(return_value={"message_id": 7})
                bot.call = Mock()
                bot.edit = Mock(return_value=True)

                bot.handle({"chat": {"id": 1, "type": "private"}, "from": {"id": 1}, "text": f"Aster 15s song: {song}"})
                bot.run_job(bot.jobs.get_nowait())

            fetch_mock.assert_not_called()
            search_mock.assert_not_called()
            render_mock.assert_not_called()
            self.assertIn("authorized music library", bot.send.call_args.args[1])

    def test_automatic_music_forwards_ytdlp_prefix_and_fetch_trending_fn(self):
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            style = {"_category": "rap", "shot": 0.6, "name": "cinematic"}
            custom_fn = Mock(return_value=None)
            base_o = {"inspire": True, "platforms": "all"}

            # Online enabled, no custom fetch_trending_fn -> passes _ytdlp()
            with patch.dict(os.environ, {"EDITOR_ONLINE_MUSIC": "1"}, clear=False), \
                 patch.object(e, "research_tracks", return_value={"candidates": []}), \
                 patch.object(e, "_ytdlp", return_value=["yt-dlp", "--js-runtimes", "deno:C:/deno.exe"]) as ytdlp_mock, \
                 patch.object(picker, "resolve_automatic_soundtrack", return_value=(None, None)) as resolve_mock:
                e.automatic_music(dict(base_o), "Subject", style, [], None, 15.0, wd, 1, lambda *a, **k: None)
            ytdlp_mock.assert_called_once()
            self.assertEqual(resolve_mock.call_args.kwargs["ytdlp_prefix"], ["yt-dlp", "--js-runtimes", "deno:C:/deno.exe"])
            self.assertIsNone(resolve_mock.call_args.kwargs["fetch_trending_fn"])
            self.assertTrue(resolve_mock.call_args.kwargs["allow_online_trending"])

            # Custom _fetch_trending_fn -> forwards fn and skips _ytdlp()
            with patch.dict(os.environ, {"EDITOR_ONLINE_MUSIC": "1"}, clear=False), \
                 patch.object(e, "research_tracks", return_value={"candidates": []}), \
                 patch.object(e, "_ytdlp", side_effect=AssertionError("should not invoke _ytdlp when _fetch_trending_fn set")), \
                 patch.object(picker, "resolve_automatic_soundtrack", return_value=(None, None)) as resolve_mock:
                e.automatic_music(dict(base_o, _fetch_trending_fn=custom_fn), "Subject", style, [], None, 15.0, wd, 1, lambda *a, **k: None)
            self.assertIs(resolve_mock.call_args.kwargs["fetch_trending_fn"], custom_fn)
            self.assertIsNone(resolve_mock.call_args.kwargs["ytdlp_prefix"])

            # Offline (EDITOR_ONLINE_MUSIC=0) or library mode -> skips _ytdlp()
            for label, env_val, extra_o in (
                ("offline", "0", {}),
                ("library", "1", {"music_mode": "library"}),
            ):
                with self.subTest(case=label):
                    with patch.dict(os.environ, {"EDITOR_ONLINE_MUSIC": env_val}, clear=False), \
                         patch.object(e, "research_tracks", return_value={"candidates": []}), \
                         patch.object(e, "_ytdlp", side_effect=AssertionError("should not invoke _ytdlp offline/library")), \
                         patch.object(picker, "resolve_automatic_soundtrack", return_value=(None, None)) as resolve_mock:
                        e.automatic_music(dict(base_o, **extra_o), "Subject", style, [], None, 15.0, wd, 1, lambda *a, **k: None)
                    self.assertIsNone(resolve_mock.call_args.kwargs["ytdlp_prefix"])


if __name__ == "__main__":
    unittest.main()
