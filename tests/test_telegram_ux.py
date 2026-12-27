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


if __name__ == "__main__":
    unittest.main()
