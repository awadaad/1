"""Comprehensive tests for studio/fx_engine.py, GPUFrameProcessor, SpringCameraTracker, and kinetic titles."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from studio import composition, fx_engine, gpu_compositor, titles
from studio.fx_engine import (
    COLOR_GRADES,
    TRANSITION_KINDS,
    VELOCITY_CURVES,
    SpringCameraTracker,
    apply_camera_fx,
    apply_grade_and_halation,
    beat_impact_shake,
    blend_transition,
    build_velocity_map,
    motion_blur_shutter_scale,
    render_kinetic_title,
    sample_velocity_time,
    spring_punch_zoom,
)
from studio.gpu_compositor import GPUFrameProcessor, get_gpu_processor


def _make_rich_frame(w: int = 320, h: int = 180, seed: int = 42) -> np.ndarray:
    """Create a deterministic, textured BGR uint8 test frame with edges, gradients & highlights."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    b = 45.0 + 130.0 * (xx / max(1, w - 1))
    g = 35.0 + 140.0 * (yy / max(1, h - 1))
    r = 60.0 + 90.0 * np.sin(xx * 0.08 + seed) * np.cos(yy * 0.08) + 60.0
    img = np.stack([b, g, r], axis=-1)
    # Crisp geometric subject in center
    img[h // 4 : 3 * h // 4, w // 3 : 2 * w // 3] = np.clip(
        img[h // 4 : 3 * h // 4, w // 3 : 2 * w // 3] * 0.5 + np.array([180, 120, 60]), 0, 255
    )
    # Bright specular highlight patch
    cv2.circle(img, (w // 2, h // 3), max(6, min(w, h) // 12), (250.0, 248.0, 255.0), -1)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


class VelocityCurveTests(unittest.TestCase):
    def test_all_curves_endpoints_monotonicity_and_derivative_accuracy(self):
        u = np.linspace(0.0, 1.0, 201)
        src_dur = 2.4
        out_dur = 1.2
        for name in VELOCITY_CURVES:
            with self.subTest(curve=name):
                tau, vel = sample_velocity_time(u, name, source_duration=src_dur, output_duration=out_dur)
                self.assertEqual(tau.shape, u.shape)
                self.assertEqual(vel.shape, u.shape)
                self.assertAlmostEqual(float(tau[0]), 0.0, places=6)
                self.assertAlmostEqual(float(tau[-1]), src_dur, places=6)
                self.assertTrue(np.all(np.isfinite(tau)))
                self.assertTrue(np.all(np.isfinite(vel)))
                self.assertTrue(np.all(np.diff(tau) >= -1e-9))
                self.assertTrue(np.all(vel > 0.0))
                # Analytic velocity matches finite-difference derivative d(tau)/d(t_out)
                dt_out = out_dur / (len(u) - 1)
                num_vel = np.gradient(tau, dt_out)
                # Exclude exact segment join / boundaries where 2nd-order finite diff smears
                interior = slice(4, -4)
                rel_err = np.median(np.abs(vel[interior] - num_vel[interior]) / np.maximum(0.2, num_vel[interior]))
                self.assertLess(float(rel_err), 0.05)

    def test_curve_kinetic_profiles(self):
        # velocity_snap: faster at edges, slow-mo pocket at middle
        _, v_start = sample_velocity_time(0.03, "velocity_snap")
        _, v_mid = sample_velocity_time(0.50, "velocity_snap")
        _, v_end = sample_velocity_time(0.97, "velocity_snap")
        self.assertGreater(v_start, v_mid * 2.0)
        self.assertGreater(v_end, v_mid * 2.0)

        # slow_to_burst: slow early, explosive late
        _, v_early = sample_velocity_time(0.15, "slow_to_burst")
        _, v_late = sample_velocity_time(0.95, "slow_to_burst")
        self.assertLess(v_early, 0.5)
        self.assertGreater(v_late, v_early * 4.0)

        # impact_ramp: fast slam right at start, slow hold afterward
        _, v_slam = sample_velocity_time(0.02, "impact_ramp")
        _, v_hold = sample_velocity_time(0.32, "impact_ramp")
        self.assertGreater(v_slam, v_hold * 3.0)

        # freeze_pop: near-freeze pocket at peak_pos, strong pop after
        _, v_freeze = sample_velocity_time(0.50, "freeze_pop", peak_pos=0.5)
        _, v_pop = sample_velocity_time(0.96, "freeze_pop", peak_pos=0.5)
        self.assertLess(v_freeze, 0.20)
        self.assertGreater(v_pop, 2.0)

        # intensity=0 reduces to exact linear
        t_lin, v_lin = sample_velocity_time(0.37, "velocity_snap", source_duration=2.0, output_duration=1.0, intensity=0.0)
        self.assertAlmostEqual(t_lin, 0.74, places=6)
        self.assertAlmostEqual(v_lin, 2.0, places=6)

    def test_build_velocity_map_and_shutter_scaling(self):
        tau, vel = build_velocity_map(60, 60.0, 1.5, curve="velocity_snap")
        self.assertEqual(len(tau), 60)
        self.assertEqual(len(vel), 60)
        self.assertAlmostEqual(float(tau[0]), 0.0, places=6)
        self.assertAlmostEqual(float(tau[-1]), 1.5, places=6)
        self.assertEqual(motion_blur_shutter_scale(0.8), 0.0)
        self.assertGreater(motion_blur_shutter_scale(3.5), motion_blur_shutter_scale(1.8))
        with self.assertRaises(ValueError):
            sample_velocity_time(0.5, "nonexistent_curve")


class CameraFXTests(unittest.TestCase):
    def test_spring_punch_zoom_overshoot_and_settle(self):
        ts = np.linspace(0.0, 1.2, 240)
        zs_in = [spring_punch_zoom(t, punch_zoom=1.20, direction="in") for t in ts]
        self.assertAlmostEqual(zs_in[0], 1.0, places=3)
        # Subtle spring overshoot above 1.20 before settling cleanly to ~1.20
        self.assertGreater(max(zs_in), 1.21)
        self.assertLess(max(zs_in), 1.30)
        self.assertAlmostEqual(zs_in[-1], 1.20, places=2)

        zs_out = [spring_punch_zoom(t, punch_zoom=1.20, direction="out") for t in ts]
        self.assertAlmostEqual(zs_out[0], 1.20, places=3)
        self.assertAlmostEqual(zs_out[-1], 1.0, places=2)

    def test_beat_impact_shake_decays_exponentially(self):
        before = beat_impact_shake(0.20, beats=(0.50,), strength=1.0)
        self.assertEqual(before, (0.0, 0.0, 0.0, 0.0))
        hit = beat_impact_shake(0.52, beats=(0.50,), strength=1.0)
        later = beat_impact_shake(0.75, beats=(0.50,), strength=1.0)
        self.assertGreater(hit[3], later[3] * 3.0)
        self.assertGreater(abs(hit[0]) + abs(hit[1]) + abs(hit[2]), 0.0)

    def test_apply_camera_fx_effects_and_identity(self):
        cpu = GPUFrameProcessor(device="cpu")
        frame = _make_rich_frame(240, 160)
        orig = frame.copy()

        # Identity fast path does not alter pixels or mutate input
        ident = apply_camera_fx(frame, processor=cpu)
        np.testing.assert_array_equal(ident, orig)
        self.assertIsNot(ident, frame)

        # Whip pan creates horizontal directional smear (horizontal gradient drops more than vertical)
        checker = np.zeros((160, 240, 3), dtype=np.uint8)
        checker[::12, :] = 220
        checker[:, ::12] = 220
        whipped = apply_camera_fx(checker, whip_dir="left", whip_amount=0.85, velocity=2.2, processor=cpu)
        gx = float(np.abs(np.diff(whipped.astype(np.float32), axis=1)).mean())
        gy = float(np.abs(np.diff(whipped.astype(np.float32), axis=0)).mean())
        self.assertLess(gx, gy * 0.75)

        # Chromatic aberration shifts R/B near frame edge while keeping G anchored
        edge_bar = np.zeros((120, 200, 3), dtype=np.uint8)
        edge_bar[:, 175:185] = 255
        ab = apply_camera_fx(edge_bar, chroma_strength=0.012, processor=cpu)
        np.testing.assert_array_equal(ab[:, :, 1], edge_bar[:, :, 1])
        self.assertGreater(float(np.abs(ab[:, :, 2].astype(float) - ab[:, :, 0].astype(float)).mean()), 1.0)

        # Radial blur + beat shake + spring punch produce valid distinct frame
        combo = apply_camera_fx(
            frame, t=0.08, duration=1.0, punch="in", punch_strength=0.18,
            beats=(0.05,), shake_strength=0.8, radial_blur=0.10, impact_strength=0.6, processor=cpu
        )
        self.assertEqual(combo.shape, frame.shape)
        self.assertEqual(combo.dtype, np.uint8)
        self.assertGreater(float(np.abs(combo.astype(float) - frame.astype(float)).mean()), 2.0)
        np.testing.assert_array_equal(frame, orig)


class ColorGradeAndHalationTests(unittest.TestCase):
    def test_all_color_grades_and_semantics(self):
        cpu = GPUFrameProcessor(device="cpu")
        frame = _make_rich_frame(200, 140)
        orig = frame.copy()

        for look in COLOR_GRADES:
            with self.subTest(look=look):
                out = apply_grade_and_halation(frame, look=look, seed=7, processor=cpu)
                self.assertEqual(out.shape, frame.shape)
                self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(frame, orig)

        # High contrast B&W must be strictly grayscale
        bw = apply_grade_and_halation(frame, look="high_contrast_bw", grain=0.0, processor=cpu)
        np.testing.assert_array_equal(bw[:, :, 0], bw[:, :, 1])
        np.testing.assert_array_equal(bw[:, :, 1], bw[:, :, 2])

        # Dark teal-orange pushes shadows cooler (+B/-R) and highlights warmer (+R/-B)
        grad = np.zeros((100, 100, 3), dtype=np.uint8)
        grad[:50, :] = 35    # shadow
        grad[50:, :] = 215   # highlight
        to = apply_grade_and_halation(grad, look="dark_teal_orange", no_glow=True, vignette=0.0, grain=0.0, processor=cpu)
        self.assertGreater(float(to[:50, :, 0].mean()), float(to[:50, :, 2].mean()))
        self.assertGreater(float(to[50:, :, 2].mean()), float(to[50:, :, 0].mean()))

        # strength=0 is exact identity
        ident = apply_grade_and_halation(frame, look="crimson_noir", strength=0.0, processor=cpu)
        np.testing.assert_array_equal(ident, frame)

        with self.assertRaises(ValueError):
            apply_grade_and_halation(frame, look="unknown_look", processor=cpu)

    def test_halation_respects_no_glow(self):
        cpu = GPUFrameProcessor(device="cpu")
        # Bright spot on dark background -> halation should create soft glow ring around spot
        img = np.full((128, 128, 3), 12, dtype=np.uint8)
        cv2.circle(img, (64, 64), 10, (255, 255, 255), -1)

        with_glow = apply_grade_and_halation(
            img, look="film_warm", no_glow=False, halation=0.55, vignette=0.0, grain=0.0, processor=cpu
        )
        no_glow = apply_grade_and_halation(
            img, look="film_warm", no_glow=True, halation=0.55, vignette=0.0, grain=0.0, processor=cpu
        )
        # Ring outside the bright disk (radius 13..24) must be noticeably brighter with halation
        yy, xx = np.mgrid[0:128, 0:128]
        ring = ((xx - 64) ** 2 + (yy - 64) ** 2 >= 13 ** 2) & ((xx - 64) ** 2 + (yy - 64) ** 2 <= 24 ** 2)
        self.assertGreater(float(with_glow[ring].mean()), float(no_glow[ring].mean()) + 6.0)


class TransitionTests(unittest.TestCase):
    def test_all_transitions_boundaries_and_behavior(self):
        cpu = GPUFrameProcessor(device="cpu")
        a = np.full((120, 180, 3), (30, 50, 170), dtype=np.uint8)
        b = np.full((120, 180, 3), (180, 90, 30), dtype=np.uint8)
        # Add texture so flow/blur have signal
        a[30:90, 40:140] = (50, 80, 210)
        b[20:100, 60:120] = (210, 130, 40)

        for kind in TRANSITION_KINDS:
            with self.subTest(kind=kind):
                f0 = blend_transition(a, b, 0.0, kind=kind, processor=cpu)
                f1 = blend_transition(a, b, 1.0, kind=kind, processor=cpu)
                fm = blend_transition(a, b, 0.5, kind=kind, processor=cpu)
                np.testing.assert_array_equal(f0, a)
                np.testing.assert_array_equal(f1, b)
                self.assertEqual(fm.shape, a.shape)
                self.assertEqual(fm.dtype, np.uint8)

    def test_flash_exponential_decay_and_no_flash_flag(self):
        cpu = GPUFrameProcessor(device="cpu")
        a = np.full((96, 128, 3), 50, dtype=np.uint8)
        b = np.full((96, 128, 3), 60, dtype=np.uint8)

        peak = blend_transition(a, b, 0.51, kind="flash", no_flash=False, processor=cpu)
        mid = blend_transition(a, b, 0.70, kind="flash", no_flash=False, processor=cpu)
        tail = blend_transition(a, b, 0.92, kind="flash", no_flash=False, processor=cpu)
        self.assertGreater(float(peak.mean()), float(mid.mean()) + 20.0)
        self.assertGreater(float(mid.mean()), float(tail.mean()) + 10.0)
        self.assertGreater(float(peak.mean()), 180.0)

        # no_flash=True must NEVER add a white flash spike
        suppressed = blend_transition(a, b, 0.51, kind="flash", no_flash=True, processor=cpu)
        np.testing.assert_array_equal(suppressed, b)

    def test_whip_direction_and_mismatched_sizes(self):
        cpu = GPUFrameProcessor(device="cpu")
        a = np.full((100, 160, 3), (20, 20, 200), dtype=np.uint8)
        b = np.full((80, 120, 3), (200, 20, 20), dtype=np.uint8)
        # whip_left: A exits left, B enters from right -> left side redder, right side bluer at midpoint
        wl = blend_transition(a, b, 0.45, kind="whip_left", processor=cpu)
        self.assertEqual(wl.shape, a.shape)
        self.assertGreater(float(wl[:, :30, 2].mean()), float(wl[:, -30:, 2].mean()))
        self.assertGreater(float(wl[:, -30:, 0].mean()), float(wl[:, :30, 0].mean()))
        # Seamless feathered whip has NO hard single-pixel box-slide seam jump at midpoint
        col_means = wl[:, :, 2].astype(np.float32).mean(axis=0)
        self.assertLess(float(np.abs(np.diff(col_means)).max()), 12.0)
        # Zero edge pop near start/end boundaries
        near_start = blend_transition(a, b, 0.01, kind="whip_left", processor=cpu)
        near_end = blend_transition(a, b, 0.99, kind="whip_left", processor=cpu)
        self.assertLess(float(np.abs(near_start.astype(float) - a.astype(float)).mean()), 1.0)
        b_resized = cv2.resize(b, (160, 100))
        self.assertLess(float(np.abs(near_end.astype(float) - b_resized.astype(float)).mean()), 1.0)


class SpringCameraTrackerTests(unittest.TestCase):
    def test_velocity_clamp_deadzone_and_hard_cut(self):
        tracker = SpringCameraTracker(fps=30.0, max_velocity=0.5, deadzone=0.015)
        tracker.reset(0.20, 0.50)

        # Micro-jitter inside deadzone does not move camera
        cx, _ = tracker.step(0.208, 0.50)
        self.assertAlmostEqual(cx, 0.20, places=5)

        # Large sudden jump from 0.20 -> 0.80 is velocity-clamped and converges smoothly
        positions = [0.20]
        for _ in range(90):
            cx, _ = tracker.step(0.80, 0.50)
            positions.append(cx)
        step_vels = np.abs(np.diff(positions)) * 30.0
        self.assertLessEqual(float(step_vels.max()), 0.5 + 1e-3)
        self.assertAlmostEqual(positions[-1], 0.80, delta=0.03)

        # Hard cut snaps immediately to new subject
        cx_cut, cy_cut = tracker.step(0.30, 0.40, hard_cut=True)
        self.assertAlmostEqual(cx_cut, 0.30, places=5)
        self.assertAlmostEqual(cy_cut, 0.40, places=5)

    def test_letterbox_bar_detection_watermark_and_reframe(self):
        # 16:9 frame with black letterbox bars top & bottom + face near upper-right
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        frame[24:156, :] = 110  # active picture inside letterbox bars
        cv2.circle(frame, (240, 54), 16, (180, 200, 230), -1)  # subject head

        tracker = SpringCameraTracker(target_aspect=9 / 16, safe_crop_bars=True, watermark_margin=0.04)
        safe = tracker.detect_safe_box(frame)
        self.assertGreater(safe[1], 0.14)
        self.assertLess(safe[3], 0.86)
        self.assertGreater(safe[0], 0.03)
        self.assertLess(safe[2], 0.97)

        cpu = GPUFrameProcessor(device="cpu")
        # Face box at (x=224, y=38, w=32, h=32) -> should frame near x=240 with headroom preserved
        out = tracker.reframe(frame, out_size=(180, 320), face_boxes=[(224, 38, 32, 32)], hard_cut=True, processor=cpu)
        self.assertEqual(out.shape, (320, 180, 3))
        self.assertEqual(out.dtype, np.uint8)
        # No black letterbox rows remain at top/bottom of reframed output
        self.assertGreater(float(out[2, :, :].mean()), 60.0)
        self.assertGreater(float(out[-3, :, :].mean()), 60.0)

    def test_composition_spring_smooth_centers_export(self):
        self.assertIs(composition.SpringCameraTracker, SpringCameraTracker)
        jumpy = np.array([0.2] * 10 + [0.8] * 30, dtype=np.float64)
        smooth = composition.spring_smooth_centers(jumpy, fps=30.0, max_velocity=0.6)
        self.assertEqual(smooth.shape, jumpy.shape)
        self.assertLessEqual(float(np.abs(np.diff(smooth)).max() * 30.0), 0.6 + 1e-3)
        self.assertGreater(smooth[-1], 0.65)


class KineticTypographyTests(unittest.TestCase):
    def test_pop_spring_and_safe_margin_clamping(self):
        # Spring pop-in overshoots > 1.0 during entry, then settles near 1.0
        scales = [titles.kinetic_pop_scale(t, 1.2)[0] for t in np.linspace(0.0, 0.4, 80)]
        self.assertGreater(max(scales), 1.02)
        self.assertEqual(titles.kinetic_pop_scale(-0.1, 1.2)[1], 0.0)
        self.assertEqual(titles.kinetic_pop_scale(1.5, 1.2)[1], 0.0)

        # Vertical 9:16 frame: even when requesting bottom-right (0.95, 0.95) at peak pop overshoot,
        # bottom 22% and right 15% MUST stay strictly clear of rendered text!
        w, h = 540, 960
        base = np.full((h, w, 3), 20, dtype=np.uint8)
        safe_x1 = int(np.floor(w * (1.0 - titles.SAFE_MARGIN_RIGHT)))
        safe_y1 = int(np.floor(h * (1.0 - titles.SAFE_MARGIN_BOTTOM)))

        for t_val in (0.08, 0.11, 0.45):
            rendered, bbox = render_kinetic_title(
                base,
                "UNSTOPPABLE MOMENTUM",
                t=t_val,
                duration=1.2,
                style="impact",
                position=(0.95, 0.95),
                no_glow=True,
                return_bbox=True,
            )
            self.assertEqual(rendered.shape, base.shape)
            x0, y0, x1, y1 = bbox
            self.assertGreater(x1, x0)
            self.assertGreater(y1, y0)
            self.assertLessEqual(x1, safe_x1)
            self.assertLessEqual(y1, safe_y1)
            # Verify actual bright text pixels do not intrude into bottom 22% or right 15%
            bright = rendered.max(axis=2) > 120
            self.assertFalse(bool(bright[safe_y1:, :].any()), f"Text intruded into bottom 22% at t={t_val}")
            self.assertFalse(bool(bright[:, safe_x1:].any()), f"Text intruded into right 15% at t={t_val}")

        # Input frame was never mutated
        self.assertTrue(np.all(base == 20))

    def test_styles_and_no_glow(self):
        frame = np.full((480, 270, 3), 18, dtype=np.uint8)
        for st in titles.TITLE_STYLES:
            out = render_kinetic_title(frame, "LEGACY", t=0.35, duration=1.0, style=st)
            self.assertEqual(out.shape, frame.shape)
            self.assertGreater(int(out.max()), 150)

        with_glow = render_kinetic_title(frame, "GLOW", t=0.35, duration=1.0, style="aura", glow_strength=0.7, no_glow=False)
        without_glow = render_kinetic_title(frame, "GLOW", t=0.35, duration=1.0, style="aura", glow_strength=0.7, no_glow=True)
        # Glow adds soft luminance around glyphs
        self.assertGreater(float(with_glow.astype(float).sum()), float(without_glow.astype(float).sum()))


class GPUFrameProcessorAndParityTests(unittest.TestCase):
    def test_transparent_cpu_fallback_when_torch_missing(self):
        with patch.dict("sys.modules", {"torch": None, "torch.nn": None, "torch.nn.functional": None}):
            proc = GPUFrameProcessor(device="auto")
            self.assertEqual(proc.backend, "cpu")
            self.assertFalse(proc.is_cuda)
            frame = _make_rich_frame(160, 120)
            resized = proc.resize(frame, (80, 60))
            self.assertEqual(resized.shape, (60, 80, 3))
            blurred = proc.gaussian_blur(frame, 2.5)
            self.assertEqual(blurred.shape, frame.shape)
            graded = apply_grade_and_halation(frame, look="dark_aura", processor=proc)
            self.assertEqual(graded.shape, frame.shape)

    def test_cached_processor_and_batch_support(self):
        p1 = get_gpu_processor("cpu")
        p2 = get_gpu_processor("cpu")
        self.assertIs(p1, p2)
        batch = np.stack([_make_rich_frame(120, 90, seed=i) for i in range(4)], axis=0)
        out = p1.resize(batch, (60, 45))
        self.assertEqual(out.shape, (4, 45, 60, 3))
        graded = p1.grade_frame(batch, contrast=0.3, saturation=1.1)
        self.assertEqual(graded.shape, batch.shape)

    def test_gpu_cpu_parity_when_cuda_available(self):
        gpu = GPUFrameProcessor(device="auto")
        if not gpu.is_cuda:
            self.skipTest("CUDA GPU not available on this host")
        cpu = GPUFrameProcessor(device="cpu")
        frame = _make_rich_frame(320, 180)
        frame2 = _make_rich_frame(320, 180, seed=99)

        # 1. Resize
        r_gpu = gpu.resize(frame, (160, 90))
        r_cpu = cpu.resize(frame, (160, 90))
        self.assertLess(float(np.abs(r_gpu.astype(float) - r_cpu.astype(float)).mean()), 2.0)

        # 2. Affine warp (zoom + slight rotation + translation)
        M = cv2.getRotationMatrix2D((160.0, 90.0), 4.0, 1.15).astype(np.float32)
        M[0, 2] += 8.0
        w_gpu = gpu.warp_affine(frame, M, (320, 180), border="reflect")
        w_cpu = cpu.warp_affine(frame, M, (320, 180), border="reflect")
        self.assertLess(float(np.abs(w_gpu.astype(float) - w_cpu.astype(float)).mean()), 2.0)

        # 3. Gaussian blur
        g_gpu = gpu.gaussian_blur(frame, 3.0)
        g_cpu = cpu.gaussian_blur(frame, 3.0)
        self.assertLess(float(np.abs(g_gpu.astype(float) - g_cpu.astype(float)).mean()), 1.5)

        # 4. Directional motion blur
        d_gpu = gpu.directional_blur(frame, 180.0, 15)
        d_cpu = cpu.directional_blur(frame, 180.0, 15)
        self.assertLess(float(np.abs(d_gpu.astype(float) - d_cpu.astype(float)).mean()), 1.5)

        # 5. Radial zoom blur
        rb_gpu = gpu.radial_zoom_blur(frame, 0.14, samples=7)
        rb_cpu = cpu.radial_zoom_blur(frame, 0.14, samples=7)
        self.assertLess(float(np.abs(rb_gpu.astype(float) - rb_cpu.astype(float)).mean()), 2.0)

        # 6. Chromatic aberration
        ca_gpu = gpu.chromatic_aberration(frame, 0.01)
        ca_cpu = cpu.chromatic_aberration(frame, 0.01)
        self.assertLess(float(np.abs(ca_gpu.astype(float) - ca_cpu.astype(float)).mean()), 1.5)

        # 7. Cinema grade + halation (grain=0 for deterministic pixel comparison)
        for look in ("dark_teal_orange", "crimson_noir", "film_warm", "high_contrast_bw", "dark_aura"):
            gr_gpu = apply_grade_and_halation(frame, look=look, grain=0.0, processor=gpu)
            gr_cpu = apply_grade_and_halation(frame, look=look, grain=0.0, processor=cpu)
            mae = float(np.abs(gr_gpu.astype(float) - gr_cpu.astype(float)).mean())
            self.assertLess(mae, 2.5, f"GPU/CPU grade parity drift too high for {look}: MAE={mae}")

        # 8. Camera FX & Transitions parity
        cam_gpu = apply_camera_fx(
            frame, t=0.08, punch="in", beats=(0.05,), shake_strength=0.6,
            whip_dir="right", whip_amount=0.5, radial_blur=0.08, chroma_strength=0.006, processor=gpu
        )
        cam_cpu = apply_camera_fx(
            frame, t=0.08, punch="in", beats=(0.05,), shake_strength=0.6,
            whip_dir="right", whip_amount=0.5, radial_blur=0.08, chroma_strength=0.006, processor=cpu
        )
        self.assertLess(float(np.abs(cam_gpu.astype(float) - cam_cpu.astype(float)).mean()), 3.0)

        for kind in ("whip_left", "zoom_in", "zoom_out", "flash"):
            tr_gpu = blend_transition(frame, frame2, 0.52, kind=kind, processor=gpu)
            tr_cpu = blend_transition(frame, frame2, 0.52, kind=kind, processor=cpu)
            self.assertLess(float(np.abs(tr_gpu.astype(float) - tr_cpu.astype(float)).mean()), 3.0)

        # 9. Direct tensor batch path on CUDA
        batch = np.stack([frame, frame2], axis=0)
        t_in = gpu.to_tensor(batch)
        self.assertTrue(t_in.is_cuda)
        t_out = gpu.grade_frame(t_in, contrast=0.35, saturation=1.1, halation_strength=0.2, vignette_strength=0.25)
        arr_out = gpu.from_tensor(t_out, single=False)
        self.assertEqual(arr_out.shape, batch.shape)
        self.assertEqual(arr_out.dtype, np.uint8)

        # 10. Fused Lab chroma scaling + single-pass glow/grade/transition parity
        lab_gpu = gpu.scale_lab_chroma(frame, 0.72)
        lab_cpu = cpu.scale_lab_chroma(frame, 0.72)
        self.assertLess(float(np.abs(lab_gpu.astype(float) - lab_cpu.astype(float)).mean()), 1.5)

        mats = [cv2.getRotationMatrix2D((160.0, 90.0), float(k) * 0.4, 1.04 + 0.01 * k).astype(np.float32) for k in range(5)]
        wb_gpu = gpu.warp_affine_blend(frame, mats, (320, 180))
        wb_cpu = cpu.warp_affine_blend(frame, mats, (320, 180))
        self.assertLess(float(np.abs(wb_gpu.astype(float) - wb_cpu.astype(float)).mean()), 2.0)

        t_prev = gpu.to_tensor(frame2)
        for kind in ("whip_left", "zoom_in", "flash"):
            sep_grade = fx_engine.process_frame_chain(frame, grade_look="dark_teal_orange", processor=gpu)
            sep_tr = blend_transition(frame2, sep_grade, 0.48, kind=kind, processor=gpu)
            fused_tr = fx_engine.process_frame_chain(
                frame, grade_look="dark_teal_orange", prev_frame=frame2, prev_tensor=t_prev,
                transition_kind=kind, transition_progress=0.48, processor=gpu,
            )
            self.assertLess(float(np.abs(fused_tr.astype(float) - sep_tr.astype(float)).mean()), 0.5)


if __name__ == "__main__":
    unittest.main()
