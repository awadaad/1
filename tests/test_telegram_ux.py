"""Offline unit tests for studio/telegram_ux.py."""
from __future__ import annotations

import unittest

from studio import telegram_ux as ux


def _all_buttons(markup: dict) -> list[dict]:
    return [btn for row in markup.get("inline_keyboard", []) for btn in row]


class MenuAndCallbackTests(unittest.TestCase):
    def test_main_menu_and_settings_keyboards_have_valid_ux_callbacks(self):
        cfg = {
            "style": "auto",
            "format": "vertical",
            "length": 20,
            "platforms": "all",
            "music_mode": "trending",
            "automusic": True,
        }
        text, kb = ux.build_main_menu(cfg, queue_count=2, active_job="Messi edit")
        self.assertIn("EditorAI Control Center", text)
        self.assertIn("20s", text)
        self.assertIn("Messi edit", text)
        self.assertIn("Queued: 2", text)
        self.assertIn("/learn", text)
        self.assertIn("opium", text)

        btns = _all_buttons(kb)
        cbs = [b["callback_data"] for b in btns]
        self.assertTrue(all(cb.startswith("ux:") for cb in cbs))
        self.assertTrue(all(len(cb.encode("utf-8")) <= 64 for cb in cbs))
        for expected in (
            "ux:nav:style",
            "ux:nav:format",
            "ux:nav:length",
            "ux:nav:platforms",
            "ux:nav:music",
            "ux:action:status",
            "ux:action:queue",
            "ux:action:diagnostics",
        ):
            self.assertIn(expected, cbs)

        # Style submenu uses open-ended learning/direction options, NOT 7 hardcoded presets
        style_text, style_kb = ux.build_settings_keyboard("style", cfg)
        style_cbs = [b["callback_data"] for b in _all_buttons(style_kb)]
        self.assertEqual(
            style_cbs,
            ["ux:style:auto", "ux:style:clean", "ux:style:dynamic", "ux:style:smooth", "ux:nav:main"],
        )
        self.assertIn("/learn", style_text)
        self.assertIn("twixtor", style_text)

        # Every settings section highlights active choice and includes Back button
        for section in ("style", "format", "length", "platforms", "music"):
            stext, skb = ux.build_settings_keyboard(section, cfg)
            self.assertTrue(stext)
            sbtns = _all_buttons(skb)
            self.assertTrue(any(b["text"].startswith("✅ ") for b in sbtns), section)
            self.assertIn("ux:nav:main", [b["callback_data"] for b in sbtns])
            self.assertTrue(all(len(b["callback_data"].encode("utf-8")) <= 64 for b in sbtns))

    def test_apply_menu_callback_updates_cfg_without_mutation_and_ignores_legacy(self):
        orig = {"format": "landscape", "length": 30, "platforms": "all", "automusic": True}

        # Legacy callbacks are cleanly ignored so Bot.on_button routes them as before
        for legacy in ("link:abc123", "hq:abc123", "del:abc123", "again:abc123"):
            res = ux.apply_menu_callback(orig, legacy)
            self.assertFalse(res["handled"])
            self.assertFalse(res["changed"])

        # Style direction selection
        r_style = ux.apply_menu_callback(orig, "ux:style:dynamic")
        self.assertTrue(r_style["handled"])
        self.assertTrue(r_style["changed"])
        self.assertEqual(r_style["cfg"]["style"], "dynamic")
        self.assertNotIn("style", orig)  # input dict not mutated
        self.assertIsNotNone(r_style["reply_markup"])

        # Length selection converts to int
        r_len = ux.apply_menu_callback(r_style["cfg"], "ux:length:15")
        self.assertEqual(r_len["cfg"]["length"], 15)
        self.assertEqual(r_len["payload"]["value"], 15)

        # Music mode syncs automusic & allow_online_trending
        r_nomusic = ux.apply_menu_callback(r_len["cfg"], "ux:music:nomusic")
        self.assertEqual(r_nomusic["cfg"]["music_mode"], "nomusic")
        self.assertFalse(r_nomusic["cfg"]["automusic"])
        self.assertFalse(r_nomusic["cfg"]["allow_online_trending"])

        r_lib = ux.apply_menu_callback(r_nomusic["cfg"], "ux:music:library")
        self.assertEqual(r_lib["cfg"]["music_mode"], "library")
        self.assertTrue(r_lib["cfg"]["automusic"])
        self.assertFalse(r_lib["cfg"]["allow_online_trending"])

        r_trend = ux.apply_menu_callback(r_lib["cfg"], "ux:music:trending")
        self.assertEqual(r_trend["cfg"]["music_mode"], "trending")
        self.assertTrue(r_trend["cfg"]["automusic"])
        self.assertTrue(r_trend["cfg"]["allow_online_trending"])

        # Format & platforms
        r_fmt = ux.apply_menu_callback(r_trend["cfg"], "ux:format:vertical")
        self.assertEqual(r_fmt["cfg"]["format"], "vertical")
        r_plat = ux.apply_menu_callback(r_fmt["cfg"], "ux:platforms:tiktok")
        self.assertEqual(r_plat["cfg"]["platforms"], "tiktok")

        # Navigation & action callbacks
        r_nav = ux.apply_menu_callback(r_plat["cfg"], "ux:nav:main")
        self.assertEqual(r_nav["kind"], "nav")
        self.assertEqual(r_nav["section"], "main")
        self.assertFalse(r_nav["changed"])

        r_act = ux.apply_menu_callback(r_plat["cfg"], "ux:action:diagnostics")
        self.assertEqual(r_act["action"], "diagnostics")

        # Invalid setting value rejected cleanly
        r_bad = ux.apply_menu_callback(orig, "ux:length:999")
        self.assertTrue(r_bad["handled"])
        self.assertFalse(r_bad["changed"])
        self.assertEqual(r_bad["kind"], "unknown")

    def test_remix_rating_and_cancel_callbacks(self):
        r_remix = ux.apply_menu_callback({}, "ux:remix:out42:faster")
        self.assertTrue(r_remix["handled"])
        self.assertEqual(r_remix["action"], "remix")
        self.assertEqual(r_remix["payload"]["oid"], "out42")
        self.assertEqual(r_remix["payload"]["preset"], "faster")
        self.assertEqual(r_remix["payload"]["overrides"]["style"], "dynamic")

        r_rate = ux.apply_menu_callback({}, "ux:rate:out42:5")
        self.assertEqual(r_rate["action"], "rate")
        self.assertEqual(r_rate["payload"], {"oid": "out42", "stars": 5})
        self.assertIn("5/5", r_rate["toast"])

        r_bad_rate = ux.apply_menu_callback({}, "ux:rate:out42:9")
        self.assertEqual(r_bad_rate["kind"], "unknown")
        self.assertIsNone(r_bad_rate["action"])

        r_cancel = ux.apply_menu_callback({}, "ux:cancel:job_99")
        self.assertEqual(r_cancel["action"], "cancel")
        self.assertEqual(r_cancel["payload"], {"job_id": "job_99"})


class LiveProgressCardTests(unittest.TestCase):
    def test_progress_bar_checklist_elapsed_and_cancel_keyboard(self):
        card = ux.format_live_progress(
            "director",
            percent=60,
            detail="Evaluating top TikTok/IG reference edits",
            subject="Cristiano Ronaldo",
            elapsed_s=65,
            job_id="job77",
        )
        self.assertIn("▓▓▓▓▓▓░░░░ 60%", card)
        self.assertIn("1. ✅ Search TT/IG/YT", card)
        self.assertIn("2. ✅ Trending Song & Vibe", card)
        self.assertIn("3. ▶️ AI Director Plan", card)
        self.assertIn("4. ⬜ GPU FX & Render", card)
        self.assertIn("5. ⬜ Mastering & Upload", card)
        self.assertIn("⏱ Elapsed: 1:05", card)
        self.assertIn("Evaluating top TikTok/IG reference edits", card)

        # Free-form stage label inference works too
        card_render = ux.format_live_progress("Rendering GPU FX frames", elapsed_s=12)
        self.assertIn("4. ▶️ GPU FX & Render", card_render)
        self.assertIn("0:12", card_render)

        kb = ux.build_progress_keyboard("job77", allow_cancel=True, include_queue_btn=True)
        cbs = [b["callback_data"] for b in _all_buttons(kb)]
        self.assertEqual(cbs, ["ux:cancel:job77", "ux:action:queue"])


class DeliveryCardAndKeyboardTests(unittest.TestCase):
    def test_delivery_caption_scannable_and_bounded_to_1000_chars(self):
        meta = {
            "subject": "Messi",
            "style": "Velocity Flow",
            "style_reason": "football + 148 BPM drop + TikTok velocity cues",
            "song": "INTERWORLD - Metamorphosis",
            "bpm": 148.2,
            "drop_s": 4.2,
            "song_platforms": ["tiktok", "ig", "yt"],
            "song_uses": 9,
            "cuts": 18,
            "width": 1080,
            "height": 1920,
            "fps": 60,
            "duration": 20.0,
            "lufs": -14.0,
        }
        cap = ux.format_delivery_caption(meta)
        self.assertLessEqual(len(cap), 1000)
        self.assertIn("Messi", cap)
        self.assertIn("Velocity Flow", cap)
        self.assertIn("INTERWORLD - Metamorphosis", cap)
        self.assertIn("148 BPM", cap)
        self.assertIn("drop 4.2s", cap)
        self.assertIn("9 edits", cap)
        self.assertIn("18 cuts", cap)
        self.assertIn("1080×1920 @ 60fps", cap)
        self.assertIn("-14.0 LUFS", cap)

        # Extreme long inputs are safely clamped <= 1000 chars
        huge = dict(meta, style_reason="x" * 900, note="y" * 900)
        self.assertLessEqual(len(ux.format_delivery_caption(huge)), 1000)

    def test_delivery_keyboard_preserves_legacy_callbacks_and_adds_remix_and_ratings(self):
        kb = ux.build_delivery_keyboard("oid_12345", has_hq_link=True, hq_size_mb=42.4, rated_stars=5)
        btns = _all_buttons(kb)
        cbs = [b["callback_data"] for b in btns]
        self.assertTrue(all(len(cb.encode("utf-8")) <= 64 for cb in cbs))
        for expected in (
            "link:oid_12345",
            "hq:oid_12345",
            "again:oid_12345",
            "del:oid_12345",
            "ux:remix:oid_12345:faster",
            "ux:remix:oid_12345:cinematic",
            "ux:remix:oid_12345:flip_format",
            "ux:rate:oid_12345:5",
            "ux:rate:oid_12345:4",
            "ux:rate:oid_12345:3",
            "ux:rate:oid_12345:2",
        ):
            self.assertIn(expected, cbs)
        # Rated star gets checkmark
        star5_btn = next(b for b in btns if b["callback_data"] == "ux:rate:oid_12345:5")
        self.assertIn("✅", star5_btn["text"])

        # Without HQ link
        kb_no_hq = ux.build_delivery_keyboard("oid_12345", has_hq_link=False)
        cbs_no_hq = [b["callback_data"] for b in _all_buttons(kb_no_hq)]
        self.assertNotIn("link:oid_12345", cbs_no_hq)
        self.assertIn("hq:oid_12345", cbs_no_hq)


class QueuePanelTests(unittest.TestCase):
    def test_queue_panel_and_per_job_cancel_keyboard(self):
        running = {"id": "j1", "subject": "Mbappe", "stage": "GPU FX & Render", "percent": 72, "elapsed_s": 44}
        queued = [
            {"id": "j2", "subject": "Porsche GT3 RS", "format": "vertical", "length": 15},
            {"id": "j3", "subject": "Travis Scott", "format": "landscape", "length": 30},
        ]
        retries = [{"oid": "o9", "subject": "Previous preview", "reason": "telegram timeout"}]

        panel = ux.format_queue_panel(running=running, queued=queued, pending_retries=retries)
        self.assertIn("Running [#j1]", panel)
        self.assertIn("Mbappe", panel)
        self.assertIn("72%", panel)
        self.assertIn("Queued (2):", panel)
        self.assertIn("Porsche GT3 RS", panel)
        self.assertIn("Pending preview retries (1):", panel)

        kb = ux.build_queue_keyboard(running=running, queued=queued)
        cbs = [b["callback_data"] for b in _all_buttons(kb)]
        self.assertIn("ux:cancel:j1", cbs)
        self.assertIn("ux:cancel:j2", cbs)
        self.assertIn("ux:cancel:j3", cbs)
        self.assertIn("ux:action:queue", cbs)
        self.assertIn("ux:nav:main", cbs)
        self.assertTrue(all(len(cb.encode("utf-8")) <= 64 for cb in cbs))

        # Idle state
        idle = ux.format_queue_panel()
        self.assertIn("Idle", idle)
        self.assertIn("Queued: none", idle)

    def test_queue_panel_preserves_multi_cut_render_label(self):
        stage = "Cut 2/2 · 🎬 Rendering the high-quality edit…"
        panel = ux.format_queue_panel(
            running={"id": "j2", "subject": "NLE Choppa", "stage": stage, "percent": 18, "elapsed_s": 1634}
        )
        self.assertIn(stage, panel)
        self.assertIn("18%", panel)


class QualityModeAndMultiCutProgressTests(unittest.TestCase):
    def test_quality_menu_normalization_hint_and_cut_count_badge(self):
        # Legacy 'quality': 'quick' and 'quality_mode': 'fast' both resolve to Fast (1 cut)
        for cfg in ({"quality": "quick"}, {"quality": "fast"}, {"quality_mode": "fast"}):
            text, kb = ux.build_main_menu(cfg)
            self.assertIn("⚡ Fast (1 cut)", text)
            mode_btn = next(b for b in _all_buttons(kb) if b["callback_data"] == "ux:nav:quality")
            self.assertIn("1 cut", mode_btn["text"])

        # Boolean candidates=True must NOT alias integer 1 (fast)
        text_bool, _ = ux.build_main_menu({"candidates": True})
        self.assertIn("Director (2 cuts · A/B)", text_bool)

        # Quality submenu shows clear hint explaining 1 vs 2 vs 4 cuts
        q_text, q_kb = ux.build_settings_keyboard("quality", {})
        self.assertIn("Fast renders 1 full cut", q_text)
        self.assertIn("Director compares 2 cuts", q_text)
        self.assertTrue(all(len(b["callback_data"].encode("utf-8")) <= 64 for b in _all_buttons(q_kb)))

        # Explicitly picking Director from an empty cfg marks changed=True to persist explicit mode
        r_dir = ux.apply_menu_callback({}, "ux:quality:director")
        self.assertTrue(r_dir["handled"])
        self.assertTrue(r_dir["changed"])
        self.assertEqual(r_dir["cfg"]["quality_mode"], "director")
        self.assertEqual(r_dir["cfg"]["candidates"], 2)
        # Picking Director again when already persisted is a no-op
        r_dir2 = ux.apply_menu_callback(r_dir["cfg"], "ux:quality:director")
        self.assertFalse(r_dir2["changed"])

    def test_live_progress_card_supports_cut_and_pass_indicators(self):
        card = ux.format_live_progress(
            "Cut 2/2 · 🎬 Rendering the high-quality edit…",
            percent=18,
            subject="NLE Choppa",
            elapsed_s=1634,
            cut_index=2,
            cut_total=2,
        )
        self.assertIn("18% · Cut 2/2", card)
        self.assertIn("4. ▶️ GPU FX & Render", card)
        self.assertIn("27:14", card)

        polish_card = ux.format_live_progress(
            "Polish 1/3 · Testing a clean cut at 4.2s instead of whip",
            percent=50,
            pass_label="Polish 1/3",
        )
        self.assertIn("50% · Polish 1/3", polish_card)
        self.assertIn("4. ▶️ GPU FX & Render", polish_card)

    def test_competition_prefixes_multi_cut_and_polish_progress_without_double_prefixing(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest import mock
        from studio import competition

        def make_metrics(weak=None, cost=0.1):
            return dict(
                soundtrack=dict(verified=True),
                watch=dict(joins=[weak] if weak else [], weak=weak, mean_cost=cost),
                faults_s={k: [] for k in ("black", "frozen", "flashcut", "soft", "repeat")},
                frames=90,
                silent=False,
                intentional_silence=False,
                av_length_gap_s=0.0,
                video_error_s=0.0,
                over_full_scale=0,
                near_static_s=[],
                audio_hash="same",
                lufs=-12.0,
            )

        events = []

        def progress(text=None, frac=None, stage=False):
            events.append((text, frac, stage))

        weak = dict(index=1, time_s=4.2, kind="whip", cost=0.8)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def render(srcs, settings, prog, work, **kw):
                work.mkdir(parents=True, exist_ok=True)
                p = kw["out_path"]
                p.write_bytes(f"cut {kw['seed']}".encode())
                prog("Checking source video metadata…", stage=True)
                prog("🎬 Rendering the high-quality edit…", stage=True)
                prog(None, frac=0.18)
                prog(None, frac=1.0)
                prog("🔁 Testing repair render 1/4 for shot 13 while preserving story evidence…", stage=True)
                prog(None, frac=0.5)
                # Already-prefixed messages must not be double-prefixed
                prog("Cut 2/2 · already prefixed", stage=False)

                def revise(index, prior=()):
                    rev_path = work / f"rev_{index}.mp4"
                    rev_path.write_bytes(b"revised")
                    prog(None, frac=0.25)
                    prog("Applying clean cut", stage=False)
                    return rev_path, {"notes": []}

                return dict(
                    path=p,
                    mode="montage",
                    timeline=[dict(t0=0.0, dur=4.2, tin=None), dict(t0=4.2, dur=4.0, tin="whip")],
                    excerpt={},
                    music=True,
                    pace=0.5,
                    _preview=lambda path: path,
                    _revise=revise,
                    transitions={"whip": 1},
                )

            with mock.patch.dict(os.environ, {"EDITOR_CANDIDATES": "2", "EDITOR_REPAIR": "1", "EDITOR_REPAIR_ROUNDS": "3"}), \
                 mock.patch.object(
                     competition,
                     "inspect_render",
                     side_effect=[make_metrics(weak=weak, cost=0.1), make_metrics(weak=weak, cost=0.2), make_metrics(weak=None, cost=0.05)],
                 ), \
                 mock.patch.object(competition, "refresh"):
                competition.compete(
                    render, None, root, root, [], dict(ai=False, pace="fast", preview=False), progress, root
                )

        texts = [t for t, _, _ in events if t]
        self.assertIn("Cut 1/2 · 🎬 Rendering the high-quality edit…", texts)
        self.assertIn("Cut 2/2 · 🎬 Rendering the high-quality edit…", texts)
        self.assertIn("Cut 1/2 · 🔁 Testing repair render 1/4 for shot 13 while preserving story evidence…", texts)
        self.assertIn("Cut 2/2 · 🔁 Testing repair render 1/4 for shot 13 while preserving story evidence…", texts)
        self.assertIn("Polish 1/3 · Testing a clean cut at 4.2s instead of whip", texts)
        self.assertIn("Polish 1/3 · Applying clean cut", texts)
        # Never bare unprefixed render banner during multi-cut competition
        self.assertNotIn("🎬 Rendering the high-quality edit…", texts)
        # Never double-prefixed
        self.assertFalse(any("Cut 2/2 · Cut 2/2" in t for t in texts))
        # Numeric frac-only updates keep text=None intact
        self.assertIn((None, 0.18, False), events)
        self.assertIn((None, 0.25, False), events)

    def test_candidate_budget_resolution_and_fast_mode_avoids_extra_renders(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest import mock
        from studio import competition

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EDITOR_CANDIDATES", None)
            os.environ.pop("EDITOR_REPAIR", None)
            os.environ.pop("EDITOR_REPAIR_ROUNDS", None)

            # Default adaptive behavior preserved: baseline=2, adaptive=True, limit=4
            self.assertEqual(competition.resolve_candidate_budget({}), (2, 2, True, 4, None))
            # Fast / quick via either 'quality' or 'quality_mode': strictly 1 cut, non-adaptive
            self.assertEqual(competition.resolve_candidate_budget({"quality": "fast"}), (1, 1, False, 1, "fast"))
            self.assertEqual(competition.resolve_candidate_budget({"quality": "Quick"}), (1, 1, False, 1, "quick"))
            self.assertEqual(competition.resolve_candidate_budget({"quality_mode": "fast"}), (1, 1, False, 1, "fast"))
            # Director & Masterpiece preserved cleanly
            self.assertEqual(competition.resolve_candidate_budget({"quality": "director"}), (2, 2, False, 2, "director"))
            self.assertEqual(competition.resolve_candidate_budget({"quality": "masterpiece"}), (4, 4, False, 4, "masterpiece"))
            # Bool candidates=True is ignored (falls back cleanly, not treated as 1)
            self.assertEqual(competition.resolve_candidate_budget({"candidates": True}), (2, 2, True, 4, None))

            # Fast mode with clean candidate 1 skips optional aesthetic-only transition polish re-renders
            weak = dict(index=1, time_s=2.0, kind="zoom", cost=0.35)
            clean_metrics = dict(
                soundtrack=dict(verified=True),
                watch=dict(joins=[weak], weak=weak, mean_cost=0.12),
                faults_s={k: [] for k in ("black", "frozen", "flashcut", "soft", "repeat")},
                frames=90,
                silent=False,
                intentional_silence=False,
                av_length_gap_s=0.0,
                video_error_s=0.0,
                over_full_scale=0,
                near_static_s=[],
                audio_hash="same",
                lufs=-14.0,
                brief_adherence={"summary": {"met": 5, "missed": 0, "uncertain": 0}},
            )
            revise = mock.Mock(side_effect=AssertionError("fast mode should skip optional taste polish when gates pass"))
            render_calls = []

            with tempfile.TemporaryDirectory() as td:
                root = Path(td)

                def render(srcs, settings, prog, work, **kw):
                    render_calls.append(kw["seed"])
                    work.mkdir(parents=True, exist_ok=True)
                    p = kw["out_path"]
                    p.write_bytes(b"fast cut 1")
                    if prog:
                        prog("🎬 Rendering the high-quality edit…", stage=True)
                    return dict(
                        path=p,
                        mode="montage",
                        timeline=[dict(t0=0.0, dur=2.0, tin=None), dict(t0=2.0, dur=2.0, tin="zoom")],
                        excerpt={},
                        music=True,
                        pace=0.5,
                        _preview=lambda path: path,
                        _revise=revise,
                        transitions={"zoom": 1},
                    )

                msgs = []
                with mock.patch.object(competition, "inspect_render", return_value=clean_metrics), \
                     mock.patch.object(competition, "refresh"):
                    res = competition.compete(
                        render, None, root, root, [],
                        dict(ai=False, quality="fast", preview=False),
                        lambda text=None, frac=None, stage=False: msgs.append(text) if text else None,
                        root,
                    )
                self.assertEqual(render_calls, [0])
                self.assertEqual(res["competition"]["trials"], 1)
                self.assertEqual(res["competition"]["candidate_policy"]["mode"], "explicit fixed count")
                revise.assert_not_called()
                # Single-cut mode keeps clean unprefixed render banner
                self.assertIn("🎬 Rendering the high-quality edit…", msgs)

                # If a brief check WAS missed in fast mode, optional repair IS still allowed to run!
                missed_metrics = dict(clean_metrics, brief_adherence={"summary": {"met": 4, "missed": 1, "uncertain": 0}})
                revise_needed = mock.Mock(return_value=(root / "rev.mp4", {"notes": []}))
                (root / "rev.mp4").write_bytes(b"revised")

                def render_missed(srcs, settings, prog, work, **kw):
                    work.mkdir(parents=True, exist_ok=True)
                    p = kw["out_path"]
                    p.write_bytes(b"fast cut missed")
                    return dict(
                        path=p,
                        mode="montage",
                        timeline=[dict(t0=0.0, dur=2.0, tin=None), dict(t0=2.0, dur=2.0, tin="zoom")],
                        excerpt={},
                        music=True,
                        pace=0.5,
                        _preview=lambda path: path,
                        _revise=revise_needed,
                        transitions={"zoom": 1},
                    )

                m2 = root / "m2"
                m2.mkdir()
                with mock.patch.object(competition, "inspect_render", side_effect=[missed_metrics, clean_metrics]), \
                     mock.patch.object(competition, "refresh"):
                    competition.compete(
                        render_missed, None, m2, m2, [],
                        dict(ai=False, quality_mode="fast", preview=False), None, m2,
                    )
                revise_needed.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
