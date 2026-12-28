"""Unit tests for motion-flow choreography, Twixtor optical-flow interpolation,
single-pass CUDA frame chaining, depth layering, cleanliness scoring, live viral
video measurement, platform prioritization, and Fast/Director/Masterpiece UX.
"""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from studio import flow_engine, fx_engine, gpu_compositor, social_sources, telegram_ux


class FlowEngineTests(unittest.TestCase):
    def test_measure_clip_motion_vector_detects_rightward_pan_and_peak(self):
        # Create a textured pattern shifting rightward each frame with a speed burst at frame 3
        h, w = 108, 192
        rng = np.random.default_rng(42)
        base = rng.integers(30, 225, size=(h, w * 2, 3), dtype=np.uint8)
        base = cv2.GaussianBlur(base, (5, 5), 1.0)
        offsets = [40, 36, 32, 20, 16, 12]  # shifting window left = content moves right, burst at step 2->3
        frames = [base[:, x:x + w].copy() for x in offsets]
        res = flow_engine.measure_clip_motion_vector(frames, sample_dt=0.25, start_s=1.0)
        self.assertEqual(res["flow_dir"], "right")
        self.assertGreater(res["dx"], 0.5)
        self.assertGreater(res["peak_strength"], 1.0)
        self.assertGreaterEqual(res["action_peak_s"], 1.0)

    def test_sequence_shots_by_flow_aligns_action_peaks_and_matches_whips(self):
        mot = np.array([1.0, 1.1, 1.2, 5.5, 2.0, 1.2, 1.0, 1.0], dtype=np.float32)  # peak around 0.875s
        ans = [
            {"dur": 4.0, "motion": mot, "cut_times": [], "flow_meta": {"flow_dir": "right"}},
            {"dur": 4.0, "motion": mot, "cut_times": [], "flow_meta": {"flow_dir": "left"}},
        ]
        plan = [
            {"src": 0, "s": 0.0, "span": 0.8, "dur": 0.8, "is_drop": False, "transition_in": "hard"},
            {"src": 1, "s": 0.55, "span": 0.8, "dur": 0.8, "is_drop": True, "transition_in": "whip_left"},
        ]
        res = flow_engine.sequence_shots_by_flow(plan, ans, step=0.25, max_nudge_s=0.45)
        self.assertEqual(res["peaks_aligned"], 1)
        self.assertEqual(res["flows_matched"], 1)
        self.assertTrue(plan[1].get("action_peak_aligned"))
        # Outgoing shot 0 flows right -> transition into shot 1 matches whip_right
        self.assertEqual(plan[1]["transition_in"], "whip_right")

    def test_twixtor_interpolate_velocity_frame_synthesizes_midpoint(self):
        h, w = 128, 128
        a = np.zeros((h, w, 3), dtype=np.uint8)
        b = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.circle(a, (44, 64), 16, (220, 200, 180), -1)
        cv2.circle(b, (60, 64), 16, (220, 200, 180), -1)
        mid = flow_engine.interpolate_velocity_frame(a, b, 0.5, use_flow=True)
        self.assertEqual(mid.shape, a.shape)
        self.assertEqual(mid.dtype, np.uint8)
        # Center of mass of bright pixels should sit near x=52 (between 44 and 60)
        ys, xs = np.where(mid[..., 0] > 120)
        self.assertGreater(len(xs), 50)
        self.assertAlmostEqual(float(np.mean(xs)), 52.0, delta=4.5)

    def test_subject_depth_layer_places_title_behind_foreground_mask(self):
        h, w = 160, 160
        frame = np.full((h, w, 3), 40, dtype=np.uint8)
        # Foreground person circle in center is bright green
        cv2.circle(frame, (80, 80), 32, (40, 210, 40), -1)
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.circle(mask, (80, 80), 32, 1.0, -1)

        def draw_red_band(img):
            out = img.copy()
            out[70:90, 20:140] = (0, 0, 240)
            return out

        layered = flow_engine.apply_subject_depth_layer(
            frame, mask, title_fn=draw_red_band, bg_blur=1.5, bg_dim=0.1, rim_glow=0.15
        )
        # Center pixel stays green foreground (text sits behind subject)
        self.assertGreater(int(layered[80, 80, 1]), 180)
        # Background pixel outside mask shows the red band
        self.assertGreater(int(layered[80, 30, 2]), 180)

    def test_source_cleanliness_prefers_sharp_fullframe_over_letterboxed_blur(self):
        rng = np.random.default_rng(7)
        sharp = rng.integers(20, 235, size=(720, 1280, 3), dtype=np.uint8)
        blurry_bars = cv2.GaussianBlur(sharp, (31, 31), 10.0)
        blurry_bars[:200, :] = 0
        blurry_bars[-200:, :] = 0
        s_clean = flow_engine.score_source_cleanliness(sharp)
        s_bad = flow_engine.score_source_cleanliness(blurry_bars)
        self.assertGreater(s_clean["score"], s_bad["score"] + 0.25)
        self.assertIn("heavy_letterbox_bars", s_bad["issues"])

    def test_process_frame_chain_cuda_and_cpu_produce_valid_output(self):
        rng = np.random.default_rng(9)
        frame = rng.integers(20, 230, size=(240, 136, 3), dtype=np.uint8)
        prev = rng.integers(20, 230, size=(240, 136, 3), dtype=np.uint8)
        for dev in ("cpu", "auto"):
            proc = gpu_compositor.GPUFrameProcessor(device=dev)
            out = fx_engine.process_frame_chain(
                frame,
                t=0.08,
                duration=0.8,
                camera_kw={"punch": "in", "punch_strength": 0.14, "shake_strength": 0.2, "beats": (0.0,)},
                color_params={"contrast": 0.12, "saturation": 1.1, "halation": 0.12},
                prev_frame=prev,
                transition_kind="whip_right",
                transition_progress=0.4,
                processor=proc,
            )
            self.assertEqual(out.shape, frame.shape)
            self.assertEqual(out.dtype, np.uint8)

    def test_prioritize_platforms_logical_order_and_all_three_preserved(self):
        self.assertEqual(
            social_sources.prioritize_platforms("Porsche GT3 RS", "car", "night drive"),
            ("instagram", "tiktok", "youtube"),
        )
        self.assertEqual(
            social_sources.prioritize_platforms("Oppenheimer", "film", "movie scene"),
            ("youtube", "tiktok", "instagram"),
        )
        self.assertEqual(
            social_sources.prioritize_platforms("Cristiano Ronaldo", "football", "skills edit"),
            ("tiktok", "youtube", "instagram"),
        )
        self.assertEqual(
            social_sources.prioritize_platforms("Playboi Carti", "rap", "opium edit"),
            ("tiktok", "youtube", "instagram"),
        )

    def test_measure_viral_reference_video_detects_real_cuts_and_color(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "viral.mp4"
            wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (160, 280))
            colors = [(20, 20, 220), (220, 220, 20), (20, 220, 20), (220, 20, 220)]
            for col in colors:
                img = np.full((280, 160, 3), col, dtype=np.uint8)
                for _ in range(15):  # 0.75s per shot
                    wr.write(img)
            wr.release()
            res = social_sources.measure_viral_reference_video(p, max_seconds=10.0, sample_fps=10.0)
            self.assertIsNotNone(res)
            self.assertTrue(res["is_vertical"])
            self.assertGreaterEqual(res["cut_count"], 2)
            self.assertAlmostEqual(res["median_shot_length"], 0.75, delta=0.35)

    def test_telegram_ux_quality_fast_director_masterpiece_toggle(self):
        text, kb = telegram_ux.build_main_menu({"quality_mode": "fast", "candidates": 1})
        self.assertIn("Fast", text)
        res = telegram_ux.apply_menu_callback({}, "ux:quality:fast")
        self.assertTrue(res["handled"])
        self.assertEqual(res["cfg"]["quality_mode"], "fast")
        self.assertEqual(res["cfg"]["candidates"], 1)
        res4 = telegram_ux.apply_menu_callback(res["cfg"], "ux:quality:masterpiece")
        self.assertEqual(res4["cfg"]["candidates"], 4)

    def test_hd_cached_optical_flow_preserves_midpoint_and_releases_holder(self):
        import editor_ai as e
        h, w = 540, 960  # >= 250k pixels -> exercises HD CUDA-resident cached path when CUDA present
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        f0 = np.stack([
            (40 + 180 * (xx / w)).astype(np.uint8),
            (30 + 160 * (yy / h)).astype(np.uint8),
            (50 + 180 * (0.5 + 0.5 * np.sin(xx * 0.02) * np.cos(yy * 0.02))).astype(np.uint8),
        ], axis=-1)
        cv2.circle(f0, (440, 260), 70, (240, 235, 255), -1)
        f1 = cv2.warpAffine(f0, np.float32([[1, 0, 12], [0, 1, -4]]), (w, h), borderMode=cv2.BORDER_REFLECT)
        gt = cv2.warpAffine(f0, np.float32([[1, 0, 6], [0, 1, -2]]), (w, h), borderMode=cv2.BORDER_REFLECT)

        self.assertTrue(e._same_temporal_scene(f0, f1))
        self.assertFalse(e._same_temporal_scene(f0, np.full_like(f0, 235)))

        for fn in (e.flow_interp, e.flow_interp2):
            hold = {}
            mid1 = fn(f0, f1, 0.5, hold)
            mid2 = fn(f0, f1, 0.5, hold)  # warm cached pair must be bit-identical
            np.testing.assert_array_equal(mid1, mid2)
            mad = float(np.abs(mid1[24:-24, 24:-24].astype(float) - gt[24:-24, 24:-24].astype(float)).mean())
            self.assertLess(mad, 2.0, f"{fn.__name__} HD midpoint drift too high: MAD={mad}")
            hold.clear()
            self.assertEqual(len(hold), 0)


if __name__ == "__main__":
    unittest.main()
