"""Pro short-form visual FX, velocity time-remapping, cinema grading, transitions & smart vertical reframing.

All frame-processing primitives accept `(H, W, 3)` uint8 BGR NumPy frames and
optionally execute on PyTorch CUDA via `studio.gpu_compositor.GPUFrameProcessor`
with transparent OpenCV/NumPy CPU fallback and tight GPU/CPU parity.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np

from .gpu_compositor import GPUFrameProcessor, get_gpu_processor
from .titles import (
    SAFE_MARGIN_BOTTOM,
    SAFE_MARGIN_LEFT,
    SAFE_MARGIN_RIGHT,
    SAFE_MARGIN_TOP,
    TITLE_STYLES,
    kinetic_pop_scale,
    render_kinetic_title,
    safe_title_box,
)

__all__ = [
    "VELOCITY_CURVES",
    "COLOR_GRADES",
    "TRANSITION_KINDS",
    "sample_velocity_time",
    "build_velocity_map",
    "motion_blur_shutter_scale",
    "spring_punch_zoom",
    "beat_impact_shake",
    "apply_camera_fx",
    "apply_grade_and_halation",
    "blend_transition",
    "SpringCameraTracker",
    "render_kinetic_title",
    "safe_title_box",
    "kinetic_pop_scale",
    "SAFE_MARGIN_BOTTOM",
    "SAFE_MARGIN_RIGHT",
    "SAFE_MARGIN_TOP",
    "SAFE_MARGIN_LEFT",
    "TITLE_STYLES",
]


# ===========================================================================
# 1. AE-Style Velocity Time-Remapping Curves (Smooth Cubic-Bezier S-Curves)
# ===========================================================================

VELOCITY_CURVES = (
    "velocity_snap",
    "slow_to_burst",
    "impact_ramp",
    "freeze_pop",
    "smooth_float",
    "linear",
)


def _cubic_bezier_eval_and_deriv(u: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> tuple[np.ndarray, np.ndarray]:
    """Invert X(s)=u on a monotonic cubic Bezier (0,0)-(x1,y1)-(x2,y2)-(1,1) and return (Y(s), dY/du)."""
    u_clamped = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    # Initial bracket + Newton-Raphson refinement for machine precision
    lo = np.zeros_like(u_clamped)
    hi = np.ones_like(u_clamped)
    s = u_clamped.copy()
    for _ in range(10):
        om = 1.0 - s
        x = 3.0 * om * om * s * x1 + 3.0 * om * s * s * x2 + s * s * s
        dx = 3.0 * om * om * x1 + 6.0 * om * s * (x2 - x1) + 3.0 * s * s * (1.0 - x2)
        err = x - u_clamped
        lo = np.where(err < 0.0, s, lo)
        hi = np.where(err > 0.0, s, hi)
        safe_dx = np.where(np.abs(dx) > 1e-7, dx, 1.0)
        cand = s - err / safe_dx
        use_newton = (np.abs(dx) > 1e-7) & (cand > lo) & (cand < hi)
        s = np.where(use_newton, cand, 0.5 * (lo + hi))

    om = 1.0 - s
    y = 3.0 * om * om * s * y1 + 3.0 * om * s * s * y2 + s * s * s
    dx = 3.0 * om * om * x1 + 6.0 * om * s * (x2 - x1) + 3.0 * s * s * (1.0 - x2)
    dy = 3.0 * om * om * y1 + 6.0 * om * s * (y2 - y1) + 3.0 * s * s * (1.0 - y2)
    slope = dy / np.maximum(dx, 1e-5)
    # Exact endpoints
    y = np.where(u_clamped <= 0.0, 0.0, np.where(u_clamped >= 1.0, 1.0, y))
    return y, np.maximum(slope, 1e-4)


def _two_segment_bezier(
    u: np.ndarray,
    split_u: float,
    split_y: float,
    left_ctrl: tuple[float, float, float, float],
    right_ctrl: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a C1-smooth two-segment piecewise cubic Bezier joined at (split_u, split_y)."""
    u_arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    su = float(max(0.08, min(0.92, split_u)))
    sy = float(max(0.08, min(0.92, split_y)))

    u_left = np.clip(u_arr / su, 0.0, 1.0)
    yl, sl = _cubic_bezier_eval_and_deriv(u_left, *left_ctrl)
    y_l = yl * sy
    d_l = sl * (sy / su)

    u_right = np.clip((u_arr - su) / (1.0 - su), 0.0, 1.0)
    yr, sr = _cubic_bezier_eval_and_deriv(u_right, *right_ctrl)
    y_r = sy + yr * (1.0 - sy)
    d_r = sr * ((1.0 - sy) / (1.0 - su))

    use_left = u_arr <= su
    y = np.where(use_left, y_l, y_r)
    d = np.where(use_left, d_l, d_r)
    return y, d


def sample_velocity_time(
    t_norm: float | np.ndarray,
    curve: str = "velocity_snap",
    *,
    source_duration: float = 1.0,
    output_duration: float = 1.0,
    peak_pos: float = 0.5,
    intensity: float = 1.0,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Map normalized output time `t_norm in [0, 1]` to `(source_time, velocity)`.

    Supports smooth AE-style cubic-bezier velocity curves:
    - `velocity_snap`: fast snap-in -> silky slow-mo pocket -> crisp snap-out
    - `slow_to_burst`: dramatic slow-mo anticipation -> explosive burst ramp
    - `impact_ramp`: ultra-fast hit slam -> dramatic slow-mo hold -> smooth recovery
    - `freeze_pop`: crisp approach -> near-frozen dramatic beat hold -> elastic pop-out
    - `smooth_float`: gentle cinematic S-curve ease-in-out
    - `linear`: constant speed baseline

    Returns `(source_t, velocity)` where `velocity = d(source_t)/d(output_t)` so
    motion blur scales naturally with instantaneous speed.
    """
    is_scalar = np.ndim(t_norm) == 0
    u = np.clip(np.asarray(t_norm, dtype=np.float64), 0.0, 1.0)
    src_dur = max(1e-6, float(source_duration))
    out_dur = max(1e-6, float(output_duration))
    pk = float(max(0.15, min(0.85, peak_pos)))
    inten = float(max(0.0, min(1.5, intensity)))
    name = str(curve or "velocity_snap").lower().strip()

    if name == "linear" or inten <= 1e-6:
        y = u.copy()
        dy_du = np.ones_like(u)
    elif name == "velocity_snap":
        # Fast snap-in (slope ~4.0), silky slow-mo pocket at peak_pos (~0.18), fast snap-out (~4.0)
        y, dy_du = _two_segment_bezier(u, pk, pk, (0.14, 0.62, 0.42, 0.90), (0.58, 0.10, 0.86, 0.38))
    elif name == "slow_to_burst":
        # Lush slow anticipation (~0.18x) accelerating smoothly into an explosive burst (~3.8x)
        y, dy_du = _cubic_bezier_eval_and_deriv(u, 0.68, 0.12, 0.88, 0.28)
    elif name == "impact_ramp":
        # Immediate explosive slam-in on cut -> sudden slow-mo savor -> gentle exit acceleration
        split_u = max(0.14, min(0.32, pk * 0.48))
        split_y = min(0.58, max(0.34, split_u * 2.1))
        # Match join slope cleanly: left end slope = (1-y2)/(1-x2)*(sy/su) = right start slope = (y1/x1)*((1-sy)/(1-su))
        k_ratio = (split_y / split_u) / ((1.0 - split_y) / (1.0 - split_u))
        y1_r = 0.08 * k_ratio
        y, dy_du = _two_segment_bezier(
            u, split_u, split_y,
            (0.10, 0.65, 0.45, 1.0 - 0.08 * 0.55 / 0.55),
            (0.55, min(0.45, y1_r), 0.84, 0.60),
        )
    elif name == "freeze_pop":
        # Crisp approach -> ultra-slow dramatic beat hold (~0.06x) -> explosive pop-out
        y, dy_du = _two_segment_bezier(u, pk, pk, (0.20, 0.58, 0.35, 0.96), (0.65, 0.04, 0.80, 0.42))
    elif name == "smooth_float":
        # Smooth cinematic S-curve ease-in-out
        y, dy_du = _cubic_bezier_eval_and_deriv(u, 0.36, 0.16, 0.64, 0.84)
    else:
        raise ValueError(f"Unknown velocity curve {curve!r}; expected one of {VELOCITY_CURVES}")

    if inten < 1.0:
        y = (1.0 - inten) * u + inten * y
        dy_du = (1.0 - inten) + inten * dy_du
    elif inten > 1.0:
        # Boost speed contrast gently while keeping monotonicity strictly guaranteed
        alpha = inten - 1.0
        y2, dy2 = _cubic_bezier_eval_and_deriv(y, 0.25, 0.25, 0.75, 0.75)
        # Re-apply a mild exaggeration of the curve around linear
        y_ex = np.clip(u + (1.0 + 0.35 * alpha) * (y - u), 0.0, 1.0)
        dy_ex = np.maximum(0.03, 1.0 + (1.0 + 0.35 * alpha) * (dy_du - 1.0))
        # Ensure exact endpoints and monotonicity
        y = y_ex
        dy_du = dy_ex
        del y2, dy2

    source_t = y * src_dur
    velocity = dy_du * (src_dur / out_dur)
    if is_scalar:
        return float(source_t), float(velocity)
    return source_t, velocity


def build_velocity_map(
    n_frames: int,
    fps: float,
    source_duration: float,
    *,
    curve: str = "velocity_snap",
    peak_pos: float = 0.5,
    intensity: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate `(tau, velocity)` arrays of length `n_frames` compatible with editor render loops."""
    n = max(1, int(n_frames))
    fps = max(1.0, float(fps))
    out_dur = n / fps
    if n == 1:
        return np.array([0.0], dtype=np.float64), np.array([float(source_duration) / out_dur], dtype=np.float64)
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    tau, vel = sample_velocity_time(
        u, curve, source_duration=source_duration, output_duration=out_dur, peak_pos=peak_pos, intensity=intensity
    )
    return np.asarray(tau, dtype=np.float64), np.asarray(vel, dtype=np.float64)


def motion_blur_shutter_scale(velocity: float, base_shutter: float = 0.5, max_shutter: float = 2.5) -> float:
    """Scale motion-blur shutter angle naturally with instantaneous velocity magnitude."""
    v = max(0.0, float(velocity))
    if v <= 1.15:
        return 0.0
    norm = min(1.0, (v - 1.15) / 2.85)
    return float(base_shutter + (max_shutter - base_shutter) * (norm ** 1.25))


# ===========================================================================
# 2. Pro Camera & Impact FX
# ===========================================================================

def spring_punch_zoom(
    t: float,
    *,
    punch_zoom: float = 1.18,
    direction: str = "in",
    stiffness: float = 180.0,
    damping: float = 14.0,
    settle_zoom: float = 1.0,
) -> float:
    """Underdamped spring-damped punch-in/out zoom with subtle natural overshoot.

    - `direction="in"`: starts near `settle_zoom`, punches quickly toward `punch_zoom` with subtle overshoot and settles cleanly.
    - `direction="out"`: starts slammed at `punch_zoom` on cut and springs back out to `settle_zoom` with subtle settle bounce.
    """
    t = max(0.0, float(t))
    k = max(10.0, float(stiffness))
    c = max(1.0, float(damping))
    omega_n = math.sqrt(k)
    zeta = c / (2.0 * omega_n)
    if zeta < 1.0:
        omega_d = omega_n * math.sqrt(1.0 - zeta * zeta)
        env = math.exp(-zeta * omega_n * t)
        response = 1.0 - env * (math.cos(omega_d * t) + (zeta * omega_n / omega_d) * math.sin(omega_d * t))
    else:
        env = math.exp(-omega_n * t)
        response = 1.0 - env * (1.0 + omega_n * t)
    if str(direction).lower() == "out":
        z = punch_zoom + (settle_zoom - punch_zoom) * response
    else:
        z = settle_zoom + (punch_zoom - settle_zoom) * response
    return float(max(0.85, z))


def beat_impact_shake(
    t: float,
    beats: Sequence[float] = (),
    *,
    strength: float = 1.0,
    decay: float = 10.5,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    """Beat-synced micro translational + rotational impact shake with exponential decay.

    Returns `(dx_norm, dy_norm, rot_deg, impact_env)` where shifts are fractions
    of frame width/height and `rot_deg` is subtle roll in degrees.
    """
    t = float(t)
    s = max(0.0, float(strength))
    if s <= 1e-5 or not beats:
        return (0.0, 0.0, 0.0, 0.0)
    dx = dy = rot = env_total = 0.0
    ph0 = float(seed) * 1.73205
    for idx, bt in enumerate(beats):
        u = t - float(bt)
        if 0.0 <= u < 0.45:
            env = math.exp(-u * float(decay))
            env_total = max(env_total, env)
            ph = ph0 + idx * 2.13
            # Layered incommensurate frequencies: crisp punch without mechanical wobble
            amp = 0.018 * s * env
            dx += amp * (0.65 * math.sin(u * 2.0 * math.pi * 14.5 + ph) + 0.35 * math.sin(u * 2.0 * math.pi * 23.7 + 1.3 * ph))
            dy += amp * 0.80 * (0.65 * math.cos(u * 2.0 * math.pi * 12.2 + ph) + 0.35 * math.sin(u * 2.0 * math.pi * 19.8 + 2.1 * ph))
            rot += 1.35 * s * env * (0.7 * math.sin(u * 2.0 * math.pi * 11.0 + ph) + 0.3 * math.cos(u * 2.0 * math.pi * 17.5 + ph))
    return (float(dx), float(dy), float(rot), float(min(1.0, env_total)))


_WHIP_ANGLES = {
    "left": (180.0, -1.0, 0.0),
    "right": (0.0, 1.0, 0.0),
    "up": (270.0, 0.0, -1.0),
    "down": (90.0, 0.0, 1.0),
}


def apply_camera_fx(
    frame: np.ndarray,
    t: float = 0.0,
    duration: float = 1.0,
    *,
    zoom: float = 1.0,
    punch: str | None = None,
    punch_strength: float = 0.16,
    beats: Sequence[float] = (),
    shake_strength: float = 0.0,
    whip_dir: str | None = None,
    whip_amount: float = 0.0,
    radial_blur: float = 0.0,
    chroma_strength: float = 0.0,
    impact_strength: float = 0.0,
    velocity: float = 1.0,
    center: tuple[float, float] = (0.5, 0.5),
    seed: int = 0,
    processor: GPUFrameProcessor | None = None,
) -> np.ndarray:
    """Apply pro AE-grade camera motion & impact FX to a BGR frame (CPU or CUDA).

    Combines spring-damped punch zoom with subtle overshoot, beat-synced micro
    translational/rotational impact shake with exponential decay, directional
    whip-pan with real directional motion blur kernel, radial zoom blur on drop
    hits, and tasteful edge-weighted chromatic aberration.
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 BGR frame (H,W,3), got {arr.shape} {arr.dtype}")

    h, w = arr.shape[:2]
    proc = processor if processor is not None else get_gpu_processor("auto")

    # 1. Compute combined zoom, translation, rotation
    z = max(0.5, float(zoom))
    if punch in ("in", "out") and abs(punch_strength) > 1e-4:
        pz = spring_punch_zoom(t, punch_zoom=1.0 + float(punch_strength), direction=punch, settle_zoom=1.0)
        z *= pz

    dx_n = dy_n = rot_deg = impact_env = 0.0
    eff_shake = max(float(shake_strength), 0.75 * float(impact_strength) if beats else 0.0)
    if eff_shake > 1e-4 and beats:
        dx_n, dy_n, rot_deg, impact_env = beat_impact_shake(t, beats, strength=eff_shake, seed=seed)
        z *= 1.0 + 0.035 * eff_shake * impact_env
    elif float(impact_strength) > 1e-4 and not beats:
        # Instantaneous hit at t=0 if no beat list provided
        impact_env = math.exp(-max(0.0, float(t)) * 10.0) * float(impact_strength)
        z *= 1.0 + 0.05 * impact_env

    whip_ang = None
    whip_amt = float(max(0.0, min(1.0, whip_amount)))
    if whip_dir and whip_amt > 1e-4:
        spec = _WHIP_ANGLES.get(str(whip_dir).lower())
        if spec is not None:
            whip_ang, wx, wy = spec
            dx_n += wx * 0.14 * whip_amt
            dy_n += wy * 0.14 * whip_amt
            rot_deg += wx * 1.8 * whip_amt

    eff_radial = float(max(0.0, radial_blur)) + 0.08 * float(max(0.0, impact_strength)) * max(impact_env, 1.0 if not beats else 0.0)
    eff_chroma = float(max(0.0, chroma_strength)) + 0.0055 * float(max(0.0, impact_strength)) * max(impact_env, 1.0 if not beats else 0.0)
    eff_chroma = min(0.014, eff_chroma)  # tasteful cinema cap — never cheap neon artifacts

    # Pure identity fast path
    if (abs(z - 1.0) < 1e-4 and abs(dx_n) < 1e-5 and abs(dy_n) < 1e-5 and abs(rot_deg) < 1e-4
            and whip_ang is None and eff_radial < 1e-4 and eff_chroma < 1e-5):
        return arr.copy()

    # Safety overscan so micro-shake & rotation never show harsh mirror edges
    safety = 1.0 + abs(dx_n) * 1.4 + abs(dy_n) * 1.4 + abs(math.radians(rot_deg)) * 0.65
    eff_z = max(z, safety) if (abs(dx_n) > 1e-4 or abs(dy_n) > 1e-4 or abs(rot_deg) > 1e-3) else z

    cx_px = float(center[0]) * (w - 1)
    cy_px = float(center[1]) * (h - 1)
    M = cv2.getRotationMatrix2D((cx_px, cy_px), rot_deg, eff_z).astype(np.float32)
    M[0, 2] += dx_n * w
    M[1, 2] += dy_n * h

    # Keep pipeline resident on GPU tensor when CUDA is active to avoid extra host transfers
    use_gpu_chain = proc.is_cuda
    cur = proc.to_tensor(arr) if use_gpu_chain else arr

    if abs(eff_z - 1.0) > 1e-4 or abs(dx_n) > 1e-5 or abs(dy_n) > 1e-5 or abs(rot_deg) > 1e-4:
        cur = proc.warp_affine(cur, M, (w, h), border="reflect")

    # Directional motion blur along whip-pan axis (scaled naturally by velocity)
    if whip_ang is not None and whip_amt > 1e-4:
        vel_boost = 1.0 + 0.35 * max(0.0, min(2.5, float(velocity) - 1.0))
        blur_len = int(round(max(3.0, min(w, h) * 0.065 * whip_amt * vel_boost)))
        if blur_len >= 3:
            cur = proc.directional_blur(cur, whip_ang, blur_len)

    # Radial zoom blur on drop hits (16-tap silky optic taper)
    if eff_radial >= 1e-3:
        cur = proc.radial_zoom_blur(cur, min(0.35, eff_radial), center=center, samples=16)

    # Subtle edge-weighted RGB chromatic aberration scaled by impact
    if eff_chroma >= 1e-4:
        cur = proc.chromatic_aberration(cur, eff_chroma, center=center)

    return proc.from_tensor(cur, single=True) if use_gpu_chain else cur


# ===========================================================================
# 3. Cinema Color Grading & Halation
# ===========================================================================

COLOR_GRADES: dict[str, dict] = {
    "dark_teal_orange": {
        "contrast": 0.42,
        "saturation": 1.12,
        "gamma": 1.06,
        "shadow_lift": 0.012,
        "highlight_rolloff": 0.35,
        # BGR deltas: teal shadows (+B, +G, -R), warm amber highlights (-B, +G, +R)
        "shadows_bgr": (0.048, 0.022, -0.036),
        "midtones_bgr": (-0.006, 0.002, 0.010),
        "highlights_bgr": (-0.042, 0.014, 0.048),
        "bw": False,
        "halation_strength": 0.24,
        "halation_threshold": 0.78,
        "halation_radius": 14.0,
        "halation_tint_bgr": (0.55, 0.80, 1.00),
        "vignette_strength": 0.18,
        "grain_strength": 0.006,
    },
    "crimson_noir": {
        "contrast": 0.56,
        "saturation": 0.72,
        "gamma": 1.12,
        "shadow_lift": 0.008,
        "highlight_rolloff": 0.32,
        "shadows_bgr": (0.014, -0.006, 0.028),
        "midtones_bgr": (-0.012, -0.010, 0.026),
        "highlights_bgr": (-0.030, -0.014, 0.058),
        "bw": False,
        "halation_strength": 0.24,
        "halation_threshold": 0.74,
        "halation_radius": 14.0,
        "halation_tint_bgr": (0.35, 0.45, 1.00),
        "vignette_strength": 0.22,
        "grain_strength": 0.007,
    },
    "cold_steel": {
        "contrast": 0.44,
        "saturation": 0.94,
        "gamma": 1.04,
        "shadow_lift": 0.008,
        "highlight_rolloff": 0.30,
        "shadows_bgr": (0.048, 0.016, -0.024),
        "midtones_bgr": (0.016, 0.006, -0.010),
        "highlights_bgr": (0.020, 0.012, -0.004),
        "bw": False,
        "halation_strength": 0.20,
        "halation_threshold": 0.78,
        "halation_radius": 12.0,
        "halation_tint_bgr": (1.00, 0.92, 0.84),
        "vignette_strength": 0.16,
        "grain_strength": 0.005,
    },
    "film_warm": {
        "contrast": 0.28,
        "saturation": 1.08,
        "gamma": 0.99,
        "shadow_lift": 0.014,
        "highlight_rolloff": 0.36,
        "shadows_bgr": (-0.008, 0.006, 0.016),
        "midtones_bgr": (-0.010, 0.006, 0.018),
        "highlights_bgr": (-0.032, 0.016, 0.038),
        "bw": False,
        "halation_strength": 0.24,
        "halation_threshold": 0.74,
        "halation_radius": 18.0,
        "halation_tint_bgr": (0.48, 0.76, 1.00),
        "vignette_strength": 0.14,
        "grain_strength": 0.007,
    },
    "high_contrast_bw": {
        "contrast": 0.68,
        "saturation": 0.0,
        "gamma": 1.04,
        "shadow_lift": 0.005,
        "highlight_rolloff": 0.30,
        "shadows_bgr": (0.0, 0.0, 0.0),
        "midtones_bgr": (0.0, 0.0, 0.0),
        "highlights_bgr": (0.0, 0.0, 0.0),
        "bw": True,
        "halation_strength": 0.16,
        "halation_threshold": 0.80,
        "halation_radius": 12.0,
        "halation_tint_bgr": (1.0, 1.0, 1.0),
        "vignette_strength": 0.20,
        "grain_strength": 0.008,
    },
    "clean_vivid": {
        "contrast": 0.24,
        "saturation": 1.15,
        "gamma": 0.99,
        "shadow_lift": 0.004,
        "highlight_rolloff": 0.26,
        "shadows_bgr": (0.008, 0.002, -0.004),
        "midtones_bgr": (0.0, 0.004, 0.004),
        "highlights_bgr": (-0.010, 0.004, 0.012),
        "bw": False,
        "halation_strength": 0.10,
        "halation_threshold": 0.84,
        "halation_radius": 10.0,
        "halation_tint_bgr": (0.88, 0.94, 1.00),
        "vignette_strength": 0.10,
        "grain_strength": 0.004,
    },
    "dark_aura": {
        "contrast": 0.52,
        "saturation": 0.96,
        "gamma": 1.08,
        "shadow_lift": 0.008,
        "highlight_rolloff": 0.34,
        "shadows_bgr": (0.042, 0.008, 0.006),
        "midtones_bgr": (0.012, 0.0, 0.006),
        "highlights_bgr": (0.016, 0.014, 0.028),
        "bw": False,
        "halation_strength": 0.28,
        "halation_threshold": 0.75,
        "halation_radius": 14.0,
        "halation_tint_bgr": (0.95, 0.88, 1.00),
        "vignette_strength": 0.20,
        "grain_strength": 0.006,
    },
    "neutral": {
        "contrast": 0.0,
        "saturation": 1.0,
        "gamma": 1.0,
        "shadow_lift": 0.0,
        "highlight_rolloff": 0.0,
        "shadows_bgr": (0.0, 0.0, 0.0),
        "midtones_bgr": (0.0, 0.0, 0.0),
        "highlights_bgr": (0.0, 0.0, 0.0),
        "bw": False,
        "halation_strength": 0.0,
        "halation_threshold": 0.85,
        "halation_radius": 10.0,
        "halation_tint_bgr": (1.0, 1.0, 1.0),
        "vignette_strength": 0.0,
        "grain_strength": 0.0,
    },
}


def apply_grade_and_halation(
    frame: np.ndarray,
    look: str = "clean_vivid",
    *,
    strength: float = 1.0,
    no_glow: bool = False,
    halation: float | None = None,
    vignette: float | None = None,
    grain: float | None = None,
    seed: int = 0,
    processor: GPUFrameProcessor | None = None,
) -> np.ndarray:
    """Apply parametric cinema color grade, highlight roll-off, halation/bloom, vignette & organic grain.

    Respects `no_glow=True` by strictly suppressing halation/bloom. Uses CUDA via
    `GPUFrameProcessor` when available and matches CPU output tightly.
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 BGR frame (H,W,3), got {arr.shape} {arr.dtype}")

    key = str(look or "clean_vivid").lower().strip()
    if key == "none":
        key = "neutral"
    if key not in COLOR_GRADES:
        raise ValueError(f"Unknown color grade look {look!r}; expected one of {tuple(COLOR_GRADES)}")

    cfg = dict(COLOR_GRADES[key])
    if no_glow:
        cfg["halation_strength"] = 0.0
    elif halation is not None:
        cfg["halation_strength"] = float(max(0.0, min(1.0, halation)))
    if vignette is not None:
        cfg["vignette_strength"] = float(max(0.0, min(0.85, vignette)))
    if grain is not None:
        cfg["grain_strength"] = float(max(0.0, min(0.15, grain)))

    proc = processor if processor is not None else get_gpu_processor("auto")
    return proc.grade_frame(arr, strength=strength, seed=seed, **cfg)


# ===========================================================================
# 4. Pro Transitions (Whip-Pan, Zoom-Through, Optical-Flow Dissolve, Flash, Cut)
# ===========================================================================

TRANSITION_KINDS = (
    "cut",
    "hard_cut",
    "whip_left",
    "whip_right",
    "whip_up",
    "whip_down",
    "zoom_in",
    "zoom_out",
    "dissolve",
    "flow_dissolve",
    "flash",
)


def _ensure_same_size(frame_a: np.ndarray, frame_b: np.ndarray, proc: GPUFrameProcessor) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(frame_a)
    b = np.asarray(frame_b)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
        raise ValueError(f"frame_a must be uint8 BGR (H,W,3), got {a.shape} {a.dtype}")
    if b.ndim != 3 or b.shape[2] != 3 or b.dtype != np.uint8:
        raise ValueError(f"frame_b must be uint8 BGR (H,W,3), got {b.shape} {b.dtype}")
    if a.shape != b.shape:
        b = proc.resize(b, (a.shape[1], a.shape[0]))
    return a, b


def _whip_ease(p: float) -> tuple[float, float]:
    """Steep S-curve displacement u(p) and normalized velocity bell v(p) peaking at p=0.5."""
    p = max(0.0, min(1.0, float(p)))
    # Quintic smoothstep -> ultra-fast whip velocity right across the cut midpoint
    u = p * p * p * (p * (p * 6.0 - 15.0) + 10.0)
    vel = math.sin(math.pi * p) ** 1.35
    return u, vel


def _flow_dissolve_cpu(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """Smooth optical-flow-assisted dissolve with safe fallback on large scene jumps."""
    h, w = a.shape[:2]
    if min(h, w) < 32:
        return cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0.0)
    try:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        sc = min(1.0, 240.0 / max(h, w))
        sw, sh = max(24, int(round(w * sc))), max(24, int(round(h * sc)))
        ga = cv2.cvtColor(cv2.resize(a, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(cv2.resize(b, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        fab = dis.calc(ga, gb, None)
        fba = dis.calc(gb, ga, None)
        # Damp large displacements so unrelated shots morph gracefully without warping artifacts
        max_disp = 0.08 * max(sw, sh)
        mag_ab = np.linalg.norm(fab, axis=2, keepdims=True)
        mag_ba = np.linalg.norm(fba, axis=2, keepdims=True)
        fab = fab * np.minimum(1.0, max_disp / np.maximum(mag_ab, 1e-5))
        fba = fba * np.minimum(1.0, max_disp / np.maximum(mag_ba, 1e-5))
        if sc < 1.0:
            fab = cv2.resize(fab, (w, h), interpolation=cv2.INTER_LINEAR) / sc
            fba = cv2.resize(fba, (w, h), interpolation=cv2.INTER_LINEAR) / sc
        gx = np.arange(w, dtype=np.float32)[None, :]
        gy = np.arange(h, dtype=np.float32)[:, None]
        wa = cv2.remap(a, gx - alpha * fab[..., 0], gy - alpha * fab[..., 1],
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wb = cv2.remap(b, gx - (1.0 - alpha) * fba[..., 0], gy - (1.0 - alpha) * fba[..., 1],
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.addWeighted(wa, 1.0 - alpha, wb, alpha, 0.0)
    except Exception:
        return cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0.0)


def blend_transition(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    progress: float,
    kind: str = "cut",
    *,
    no_flash: bool = False,
    no_glow: bool = False,
    strength: float = 1.0,
    use_flow: bool = True,
    processor: GPUFrameProcessor | None = None,
) -> np.ndarray:
    """Blend outgoing `frame_a` into incoming `frame_b` at normalized `progress in [0, 1]`.

    Supported transitions:
    - `cut` / `hard_cut`: crisp frame-accurate hard cut at `progress >= 0.5`
    - `whip_left`, `whip_right`, `whip_up`, `whip_down`: directional whip-pan slide with real directional motion blur
    - `zoom_in`, `zoom_out`: momentum-matched zoom-through with concentric radial zoom blur
    - `dissolve` / `flow_dissolve`: smooth S-curve optical-flow-assisted dissolve
    - `flash`: clean exponential-decay exposure flash (respects `no_flash=True` -> clean cut)
    """
    proc = processor if processor is not None else get_gpu_processor("auto")
    a, b = _ensure_same_size(frame_a, frame_b, proc)
    p = float(max(0.0, min(1.0, progress)))
    k = str(kind or "cut").lower().strip()
    s = float(max(0.0, min(1.5, strength)))
    h, w = a.shape[:2]

    if k not in TRANSITION_KINDS:
        raise ValueError(f"Unknown transition kind {kind!r}; expected one of {TRANSITION_KINDS}")

    if p <= 0.0:
        return a.copy()
    if p >= 1.0:
        return b.copy()

    if k in ("cut", "hard_cut"):
        return a.copy() if p < 0.5 else b.copy()

    if k == "flash":
        base = a.copy() if p < 0.5 else b.copy()
        if no_flash or s <= 1e-4:
            return base
        # Asymmetric cinema flash: brief fast pre-rise (0.25..0.5), smooth exponential decay (0.5..1.0)
        if p < 0.5:
            rise = max(0.0, (p - 0.25) / 0.25)
            flash_amt = 0.65 * (rise ** 2.2) * min(1.0, s)
        else:
            flash_amt = 0.82 * math.exp(-(p - 0.5) * 6.5) * min(1.0, s)
        if flash_amt <= 1e-3:
            return base
        # Soft warm-white filmic screen exposure (never flat clipping)
        if proc.is_cuda:
            t = proc.to_tensor(base)
            tint = proc._torch.tensor([0.92, 0.97, 1.0], device=t.device, dtype=t.dtype).view(1, 3, 1, 1)
            out_t = 1.0 - (1.0 - t) * (1.0 - flash_amt * tint)
            if not no_glow and flash_amt > 0.12:
                blur_t = proc.gaussian_blur(out_t, max(2.0, min(w, h) * 0.015))
                out_t = (1.0 - (1.0 - out_t) * (1.0 - blur_t * (0.28 * flash_amt))).clamp(0.0, 1.0)
            return proc.from_tensor(out_t, single=True)
        f = base.astype(np.float32) * (1.0 / 255.0)
        tint = np.array([0.92, 0.97, 1.0], dtype=np.float32).reshape(1, 1, 3)
        out_f = 1.0 - (1.0 - f) * (1.0 - flash_amt * tint)
        if not no_glow and flash_amt > 0.12:
            blur_f = cv2.GaussianBlur(out_f, (0, 0), max(2.0, min(w, h) * 0.015))
            out_f = 1.0 - (1.0 - out_f) * (1.0 - blur_f * (0.28 * flash_amt))
        return np.clip(np.rint(out_f * 255.0), 0, 255).astype(np.uint8)

    if k in ("dissolve", "flow_dissolve"):
        alpha = p * p * (3.0 - 2.0 * p)
        if use_flow and not proc.is_cuda:
            return _flow_dissolve_cpu(a, b, alpha)
        if use_flow and k == "flow_dissolve":
            return _flow_dissolve_cpu(a, b, alpha)
        return proc.blend(a, b, alpha)

    if k.startswith("whip_"):
        direction = k.split("_", 1)[1]
        angle_deg, sx, sy = _WHIP_ANGLES[direction]
        u, vel = _whip_ease(p)
        # Seamless sub-pixel AE whip-pan: slide A out & B in continuously with a wide
        # cubic-Hermite feathered blend across the moving boundary + full directional
        # motion-blur streak (ZERO hard vertical box seam or reflected border bar!).
        is_horiz = direction in ("left", "right")
        axis_dim = w if is_horiz else h
        feather = max(3.0, axis_dim * 0.24 * vel)
        if direction == "left":
            Ma = np.array([[1.0, 0.0, -u * w], [0.0, 1.0, 0.0]], dtype=np.float32)
            Mb = np.array([[1.0, 0.0, (1.0 - u) * w], [0.0, 1.0, 0.0]], dtype=np.float32)
            split_pos = (1.0 - u) * (w + 2.0 * feather) - feather
            coords = np.arange(w, dtype=np.float32)
            t_mask = np.clip((coords - split_pos) / feather * 0.5 + 0.5, 0.0, 1.0)
            m1d = (t_mask * t_mask * (3.0 - 2.0 * t_mask)).astype(np.float32)
        elif direction == "right":
            Ma = np.array([[1.0, 0.0, u * w], [0.0, 1.0, 0.0]], dtype=np.float32)
            Mb = np.array([[1.0, 0.0, -(1.0 - u) * w], [0.0, 1.0, 0.0]], dtype=np.float32)
            split_pos = u * (w + 2.0 * feather) - feather
            coords = np.arange(w, dtype=np.float32)
            t_mask = np.clip((split_pos - coords) / feather * 0.5 + 0.5, 0.0, 1.0)
            m1d = (t_mask * t_mask * (3.0 - 2.0 * t_mask)).astype(np.float32)
        elif direction == "up":
            Ma = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -u * h]], dtype=np.float32)
            Mb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, (1.0 - u) * h]], dtype=np.float32)
            split_pos = (1.0 - u) * (h + 2.0 * feather) - feather
            coords = np.arange(h, dtype=np.float32)
            t_mask = np.clip((coords - split_pos) / feather * 0.5 + 0.5, 0.0, 1.0)
            m1d = (t_mask * t_mask * (3.0 - 2.0 * t_mask)).astype(np.float32)
        else:  # down
            Ma = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, u * h]], dtype=np.float32)
            Mb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -(1.0 - u) * h]], dtype=np.float32)
            split_pos = u * (h + 2.0 * feather) - feather
            coords = np.arange(h, dtype=np.float32)
            t_mask = np.clip((split_pos - coords) / feather * 0.5 + 0.5, 0.0, 1.0)
            m1d = (t_mask * t_mask * (3.0 - 2.0 * t_mask)).astype(np.float32)

        blur_len = int(round(axis_dim * 0.11 * vel * s))
        use_gpu_chain = proc.is_cuda
        if use_gpu_chain:
            ta = proc.warp_affine(proc.to_tensor(a), Ma, (w, h), border="reflect")
            tb = proc.warp_affine(proc.to_tensor(b), Mb, (w, h), border="reflect")
            mt = proc._torch.from_numpy(m1d).to(device=ta.device, dtype=ta.dtype)
            mt = mt.view(1, 1, 1, w) if is_horiz else mt.view(1, 1, h, 1)
            cur = ta * (1.0 - mt) + tb * mt
            if blur_len >= 3:
                cur = proc.directional_blur(cur, angle_deg, blur_len)
            if vel * s > 0.35:
                cur = proc.chromatic_aberration(cur, min(0.007, 0.0045 * vel * s))
            return proc.from_tensor(cur, single=True)
        wa = proc.warp_affine(a, Ma, (w, h), border="reflect")
        wb = proc.warp_affine(b, Mb, (w, h), border="reflect")
        m_np = m1d.reshape(1, w, 1) if is_horiz else m1d.reshape(h, 1, 1)
        cur = np.clip(np.rint(wa.astype(np.float32) * (1.0 - m_np) + wb.astype(np.float32) * m_np), 0, 255).astype(np.uint8)
        if blur_len >= 3:
            cur = proc.directional_blur(cur, angle_deg, blur_len)
        if vel * s > 0.35:
            cur = proc.chromatic_aberration(cur, min(0.007, 0.0045 * vel * s))
        return cur

    if k in ("zoom_in", "zoom_out"):
        u, vel = _whip_ease(p)
        # Smooth crossfade concentrated around peak optical blur midpoint
        mix = float(max(0.0, min(1.0, (p - 0.24) / 0.48)))
        mix = mix * mix * (3.0 - 2.0 * mix)
        cx_px, cy_px = (w - 1) * 0.5, (h - 1) * 0.5
        if k == "zoom_in":
            # Outgoing A rushes cleanly inward (1.0 -> 1.75); incoming B settles smoothly
            # forward with tiny (<4%) overscan masked strictly inside peak radial blur
            # (eliminates ugly wide reflect-mirrored border frames!).
            za = 1.0 + 0.75 * s * (u ** 1.40)
            zb = max(0.86, 1.0 - 0.16 * s * ((1.0 - u) ** 1.85))
        else:
            za = max(0.86, 1.0 - 0.16 * s * (u ** 1.85))
            zb = 1.0 + 0.75 * s * ((1.0 - u) ** 1.40)

        Ma = np.array([[za, 0.0, cx_px * (1.0 - za)], [0.0, za, cy_px * (1.0 - za)]], dtype=np.float32)
        Mb = np.array([[zb, 0.0, cx_px * (1.0 - zb)], [0.0, zb, cy_px * (1.0 - zb)]], dtype=np.float32)
        rad = min(0.24, 0.18 * vel * s)
        use_gpu_chain = proc.is_cuda
        if use_gpu_chain:
            ta = proc.warp_affine(proc.to_tensor(a), Ma, (w, h), border="reflect")
            tb = proc.warp_affine(proc.to_tensor(b), Mb, (w, h), border="reflect")
            cur = proc.blend(ta, tb, mix)
            if rad >= 0.006:
                cur = proc.radial_zoom_blur(cur, rad, samples=18)
            if vel * s > 0.42:
                cur = proc.chromatic_aberration(cur, min(0.006, 0.0038 * vel * s))
            return proc.from_tensor(cur, single=True)
        wa = proc.warp_affine(a, Ma, (w, h), border="reflect")
        wb = proc.warp_affine(b, Mb, (w, h), border="reflect")
        cur = proc.blend(wa, wb, mix)
        if rad >= 0.006:
            cur = proc.radial_zoom_blur(cur, rad, samples=18)
        if vel * s > 0.42:
            cur = proc.chromatic_aberration(cur, min(0.006, 0.0038 * vel * s))
        return cur

    return b.copy()


# ===========================================================================
# 5. Smart Vertical 9:16 Auto-Reframe (Spring-Damped Subject Camera Tracker)
# ===========================================================================

class SpringCameraTracker:
    """Smooth spring-damped vertical (9:16) auto-reframer with velocity clamping & safe-crop support.

    Eliminates jittery crop jumps, protects headroom on detected faces, clamps
    pan speed for cinematic camera feel, and automatically trims letterbox /
    pillarbox bars and optional TikTok/IG watermark margins.
    """

    def __init__(
        self,
        target_aspect: float = 9.0 / 16.0,
        *,
        fps: float = 30.0,
        stiffness: float = 28.0,
        damping: float = 10.6,
        max_velocity: float = 0.65,
        deadzone: float = 0.015,
        headroom_bias: float = 0.36,
        safe_crop_bars: bool = True,
        watermark_margin: float = 0.0,
        zoom: float = 1.0,
    ):
        self.target_aspect = float(max(0.25, min(4.0, target_aspect)))
        self.fps = float(max(1.0, fps))
        self.stiffness = float(max(2.0, stiffness))
        self.damping = float(max(0.5, damping))
        self.max_velocity = float(max(0.05, max_velocity))
        self.deadzone = float(max(0.0, min(0.2, deadzone)))
        self.headroom_bias = float(max(0.2, min(0.6, headroom_bias)))
        self.safe_crop_bars = bool(safe_crop_bars)
        self.watermark_margin = float(max(0.0, min(0.18, watermark_margin)))
        self.zoom = float(max(1.0, min(2.5, zoom)))
        self.cx = 0.5
        self.cy = 0.5
        self.vx = 0.0
        self.vy = 0.0
        self._initialized = False

    def reset(self, cx: float = 0.5, cy: float = 0.5) -> None:
        self.cx = float(max(0.0, min(1.0, cx)))
        self.cy = float(max(0.0, min(1.0, cy)))
        self.vx = 0.0
        self.vy = 0.0
        self._initialized = True

    def detect_safe_box(self, frame: np.ndarray) -> tuple[float, float, float, float]:
        """Detect black letterbox/pillarbox bars and apply optional watermark safe margin.

        Returns normalized `(x0, y0, x1, y1)` content box in `[0, 1]`.
        """
        arr = np.asarray(frame)
        h, w = arr.shape[:2]
        x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
        if self.safe_crop_bars and min(h, w) >= 16:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
            row_mean = gray.mean(axis=1)
            row_std = gray.std(axis=1)
            col_mean = gray.mean(axis=0)
            col_std = gray.std(axis=0)
            # Only consider bars if overall frame actually has bright/detailed interior content
            if float(gray.mean()) > 16.0 or float(gray.max()) > 40.0:
                is_bar_row = (row_mean < 12.0) & (row_std < 8.0)
                is_bar_col = (col_mean < 12.0) & (col_std < 8.0)
                max_y = int(h * 0.28)
                max_x = int(w * 0.28)
                top = 0
                while top < max_y and is_bar_row[top]:
                    top += 1
                bot = h
                while bot > h - max_y and is_bar_row[bot - 1]:
                    bot -= 1
                left = 0
                while left < max_x and is_bar_col[left]:
                    left += 1
                right = w
                while right > w - max_x and is_bar_col[right - 1]:
                    right -= 1
                if bot - top >= h * 0.44:
                    y0, y1 = top / h, bot / h
                if right - left >= w * 0.44:
                    x0, x1 = left / w, right / w

        if self.watermark_margin > 0.0:
            mw = self.watermark_margin
            nx0 = min(0.45, x0 + mw)
            ny0 = min(0.45, y0 + mw)
            nx1 = max(nx0 + 0.1, x1 - mw)
            ny1 = max(ny0 + 0.1, y1 - mw)
            x0, y0, x1, y1 = nx0, ny0, nx1, ny1
        return (float(x0), float(y0), float(x1), float(y1))

    def estimate_subject_center(
        self,
        frame: np.ndarray,
        *,
        prev_frame: np.ndarray | None = None,
        face_boxes: Sequence[tuple[float, float, float, float]] | None = None,
        saliency_center: tuple[float, float] | None = None,
        safe_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    ) -> tuple[float, float, float]:
        """Estimate normalized `(target_cx, target_cy, confidence)` using faces, saliency & motion."""
        arr = np.asarray(frame)
        h, w = arr.shape[:2]

        # Priority 1: explicit face boxes (x, y, bw, bh) in normalized [0,1] or pixel coords
        if face_boxes:
            best = None
            for box in face_boxes:
                if len(box) < 4:
                    continue
                bx, by, bw, bh = map(float, box[:4])
                if max(bx, by, bw, bh) > 1.01:
                    bx, by, bw, bh = bx / w, by / h, bw / w, bh / h
                if bw <= 1e-4 or bh <= 1e-4:
                    continue
                area = bw * bh
                fcx = bx + 0.5 * bw
                # Protect headroom: anchor vertical target slightly below top of head
                fcy = max(0.0, min(1.0, by + self.headroom_bias * bh + 0.12 * bh))
                score = area * (1.15 - 0.3 * abs(fcx - 0.5))
                if best is None or score > best[0]:
                    best = (score, fcx, fcy)
            if best is not None:
                return (float(max(0.0, min(1.0, best[1]))), float(max(0.0, min(1.0, best[2]))), 1.0)

        # Priority 2: explicit saliency center
        if saliency_center is not None:
            scx, scy = float(saliency_center[0]), float(saliency_center[1])
            if max(scx, scy) > 1.01:
                scx, scy = scx / w, scy / h
            return (float(max(0.0, min(1.0, scx))), float(max(0.0, min(1.0, scy))), 0.9)

        # Priority 3: fast lightweight saliency + motion energy centroid inside safe_box
        sx0, sy0, sx1, sy1 = safe_box
        ix0, iy0 = int(round(sx0 * w)), int(round(sy0 * h))
        ix1, iy1 = max(ix0 + 2, int(round(sx1 * w))), max(iy0 + 2, int(round(sy1 * h)))
        roi = arr[iy0:iy1, ix0:ix1]
        tw = min(160, roi.shape[1])
        th = max(12, int(round(tw * roi.shape[0] / max(1, roi.shape[1]))))
        small = cv2.resize(roi, (tw, th), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Edge + local contrast saliency
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        sal = np.hypot(gx, gy)
        # Boost with temporal motion if previous frame is supplied
        if prev_frame is not None and prev_frame.shape == arr.shape:
            proi = prev_frame[iy0:iy1, ix0:ix1]
            pgray = cv2.cvtColor(cv2.resize(proi, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
            mot = np.abs(gray - pgray)
            sal = sal + 1.8 * mot

        # Soft center-upper prior so edge logos/corners don't hijack framing
        yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
        nx = (xx + 0.5) / tw
        ny = (yy + 0.5) / th
        prior = np.exp(-(((nx - 0.5) / 0.48) ** 2 + ((ny - 0.44) / 0.48) ** 2))
        weight = np.maximum(0.0, sal - float(np.percentile(sal, 55))) * prior
        total_w = float(weight.sum())
        if total_w <= 1e-4:
            return (0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1), 0.25)

        rx = float((weight * nx).sum() / total_w)
        ry = float((weight * ny).sum() / total_w)
        # Map back to full-frame normalized coordinates
        cx = sx0 + rx * (sx1 - sx0)
        cy = sy0 + ry * (sy1 - sy0)
        conf = min(1.0, total_w / (tw * th * 25.0))
        return (float(cx), float(cy), float(max(0.2, conf)))

    def step(
        self,
        target_cx: float,
        target_cy: float = 0.5,
        *,
        dt: float | None = None,
        confidence: float = 1.0,
        hard_cut: bool = False,
    ) -> tuple[float, float]:
        """Advance spring-damped camera toward `(target_cx, target_cy)` with velocity clamping."""
        tcx = float(max(0.0, min(1.0, target_cx)))
        tcy = float(max(0.0, min(1.0, target_cy)))
        if hard_cut or not self._initialized:
            self.reset(tcx, tcy)
            return (self.cx, self.cy)

        step_dt = float(dt) if dt is not None else (1.0 / self.fps)
        step_dt = max(1e-4, min(0.2, step_dt))
        conf = float(max(0.0, min(1.0, confidence)))

        # Sub-step for unconditional numerical stability even at low FPS
        substeps = max(1, int(math.ceil(step_dt / 0.01)))
        h_dt = step_dt / substeps
        eff_k = self.stiffness * (0.25 + 0.75 * conf)
        for _ in range(substeps):
            ex = tcx - self.cx
            ey = tcy - self.cy
            # Deadzone suppresses micro-jitter on stationary talking heads
            if abs(ex) < self.deadzone:
                ex = 0.0
            if abs(ey) < self.deadzone:
                ey = 0.0
            ax = eff_k * ex - self.damping * self.vx
            ay = eff_k * ey - self.damping * self.vy
            self.vx += ax * h_dt
            self.vy += ay * h_dt
            # Velocity clamp prevents jarring whip jumps across wide frames
            speed = math.hypot(self.vx, self.vy)
            if speed > self.max_velocity:
                sc = self.max_velocity / speed
                self.vx *= sc
                self.vy *= sc
            self.cx = float(max(0.0, min(1.0, self.cx + self.vx * h_dt)))
            self.cy = float(max(0.0, min(1.0, self.cy + self.vy * h_dt)))
        return (self.cx, self.cy)

    def crop_rect(
        self,
        frame_shape: tuple[int, ...],
        cx: float | None = None,
        cy: float | None = None,
        safe_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    ) -> tuple[int, int, int, int]:
        """Compute exact integer `(x0, y0, x1, y1)` crop box inside `safe_box` matching `target_aspect`."""
        h, w = int(frame_shape[0]), int(frame_shape[1])
        sx0, sy0, sx1, sy1 = safe_box
        bx0 = int(round(sx0 * w))
        by0 = int(round(sy0 * h))
        bx1 = max(bx0 + 2, int(round(sx1 * w)))
        by1 = max(by0 + 2, int(round(sy1 * h)))
        bw = bx1 - bx0
        bh = by1 - by0

        # Largest rectangle of `target_aspect` fitting inside safe box, scaled by zoom
        if bw / max(1, bh) > self.target_aspect:
            ch = bh / self.zoom
            cw = ch * self.target_aspect
        else:
            cw = bw / self.zoom
            ch = cw / self.target_aspect
        cw_i = max(2, min(bw, int(round(cw))))
        ch_i = max(2, min(bh, int(round(ch))))

        use_cx = (self.cx if cx is None else float(cx)) * w
        use_cy = (self.cy if cy is None else float(cy)) * h
        x0 = int(round(use_cx - cw_i * 0.5))
        y0 = int(round(use_cy - ch_i * 0.5))
        x0 = max(bx0, min(bx1 - cw_i, x0))
        y0 = max(by0, min(by1 - ch_i, y0))
        return (x0, y0, x0 + cw_i, y0 + ch_i)

    def reframe(
        self,
        frame: np.ndarray,
        out_size: tuple[int, int] = (1080, 1920),
        *,
        prev_frame: np.ndarray | None = None,
        face_boxes: Sequence[tuple[float, float, float, float]] | None = None,
        saliency_center: tuple[float, float] | None = None,
        hard_cut: bool = False,
        processor: GPUFrameProcessor | None = None,
    ) -> np.ndarray:
        """One-call smooth vertical auto-reframe from any source aspect to `out_size=(w, h)`."""
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError(f"Expected uint8 BGR frame (H,W,3), got {arr.shape} {arr.dtype}")
        safe_box = self.detect_safe_box(arr)
        tcx, tcy, conf = self.estimate_subject_center(
            arr, prev_frame=prev_frame, face_boxes=face_boxes, saliency_center=saliency_center, safe_box=safe_box
        )
        cx, cy = self.step(tcx, tcy, confidence=conf, hard_cut=hard_cut)
        rect = self.crop_rect(arr.shape, cx=cx, cy=cy, safe_box=safe_box)
        proc = processor if processor is not None else get_gpu_processor("auto")
        return proc.crop_and_resize(arr, rect, (int(out_size[0]), int(out_size[1])))


def _blend_transition_gpu(
    proc: GPUFrameProcessor,
    ta,
    tb,
    p: float,
    k: str,
    *,
    no_flash: bool = False,
    no_glow: bool = False,
    strength: float = 1.0,
):
    """Execute supported transitions directly on GPU float32 `(1, 3, H, W)` tensors without CPU roundtrips."""
    torch = proc._torch
    with torch.no_grad():
        h, w = int(tb.shape[-2]), int(tb.shape[-1])
        if int(ta.shape[-2]) != h or int(ta.shape[-1]) != w:
            ta = proc.resize(ta, (w, h))
        s = float(max(0.0, min(1.5, strength)))
        if p <= 0.0:
            return ta
        if p >= 1.0:
            return tb
        if k in ("cut", "hard_cut"):
            return ta if p < 0.5 else tb
        if k == "flash":
            base_t = ta if p < 0.5 else tb
            if no_flash or s <= 1e-4:
                return base_t
            if p < 0.5:
                rise = max(0.0, (p - 0.25) / 0.25)
                flash_amt = 0.65 * (rise ** 2.2) * min(1.0, s)
            else:
                flash_amt = 0.82 * math.exp(-(p - 0.5) * 6.5) * min(1.0, s)
            if flash_amt <= 1e-3:
                return base_t
            tkey = ("flash_tint", str(base_t.device))
            tint = proc._kernel_cache.get(tkey)
            if tint is None:
                tint = torch.tensor([0.92, 0.97, 1.0], device=base_t.device, dtype=base_t.dtype).view(1, 3, 1, 1)
                proc._bounded_cache_set(proc._kernel_cache, tkey, tint)
            out_t = 1.0 - (1.0 - base_t) * (1.0 - flash_amt * tint)
            if not no_glow and flash_amt > 0.12:
                blur_t = proc.gaussian_blur(out_t, max(2.0, min(w, h) * 0.015))
                out_t = (1.0 - (1.0 - out_t) * (1.0 - blur_t * (0.28 * flash_amt))).clamp(0.0, 1.0)
            return out_t
        if k == "dissolve":
            alpha = p * p * (3.0 - 2.0 * p)
            return proc.blend(ta, tb, alpha)
        if k.startswith("whip_"):
            direction = k.split("_", 1)[1]
            angle_deg, _, _ = _WHIP_ANGLES[direction]
            u, vel = _whip_ease(p)
            is_horiz = direction in ("left", "right")
            axis_dim = w if is_horiz else h
            feather = max(3.0, axis_dim * 0.24 * vel)
            if direction == "left":
                Ma = np.array([[1.0, 0.0, -u * w], [0.0, 1.0, 0.0]], dtype=np.float32)
                Mb = np.array([[1.0, 0.0, (1.0 - u) * w], [0.0, 1.0, 0.0]], dtype=np.float32)
                split_pos = (1.0 - u) * (w + 2.0 * feather) - feather
                coords = np.arange(w, dtype=np.float32)
                t_mask = np.clip((coords - split_pos) / feather * 0.5 + 0.5, 0.0, 1.0)
            elif direction == "right":
                Ma = np.array([[1.0, 0.0, u * w], [0.0, 1.0, 0.0]], dtype=np.float32)
                Mb = np.array([[1.0, 0.0, -(1.0 - u) * w], [0.0, 1.0, 0.0]], dtype=np.float32)
                split_pos = u * (w + 2.0 * feather) - feather
                coords = np.arange(w, dtype=np.float32)
                t_mask = np.clip((split_pos - coords) / feather * 0.5 + 0.5, 0.0, 1.0)
            elif direction == "up":
                Ma = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -u * h]], dtype=np.float32)
                Mb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, (1.0 - u) * h]], dtype=np.float32)
                split_pos = (1.0 - u) * (h + 2.0 * feather) - feather
                coords = np.arange(h, dtype=np.float32)
                t_mask = np.clip((coords - split_pos) / feather * 0.5 + 0.5, 0.0, 1.0)
            else:
                Ma = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, u * h]], dtype=np.float32)
                Mb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -(1.0 - u) * h]], dtype=np.float32)
                split_pos = u * (h + 2.0 * feather) - feather
                coords = np.arange(h, dtype=np.float32)
                t_mask = np.clip((split_pos - coords) / feather * 0.5 + 0.5, 0.0, 1.0)
            m1d = (t_mask * t_mask * (3.0 - 2.0 * t_mask)).astype(np.float32)
            blur_len = int(round(axis_dim * 0.11 * vel * s))
            wa = proc.warp_affine(ta, Ma, (w, h), border="reflect")
            wb = proc.warp_affine(tb, Mb, (w, h), border="reflect")
            mt = torch.from_numpy(m1d).to(device=wa.device, dtype=wa.dtype)
            mt = mt.view(1, 1, 1, w) if is_horiz else mt.view(1, 1, h, 1)
            cur = wa * (1.0 - mt) + wb * mt
            if blur_len >= 3:
                cur = proc.directional_blur(cur, angle_deg, blur_len)
            if vel * s > 0.35:
                cur = proc.chromatic_aberration(cur, min(0.007, 0.0045 * vel * s))
            return cur
        if k in ("zoom_in", "zoom_out"):
            u, vel = _whip_ease(p)
            mix = float(max(0.0, min(1.0, (p - 0.24) / 0.48)))
            mix = mix * mix * (3.0 - 2.0 * mix)
            cx_px, cy_px = (w - 1) * 0.5, (h - 1) * 0.5
            if k == "zoom_in":
                za = 1.0 + 0.75 * s * (u ** 1.40)
                zb = max(0.86, 1.0 - 0.16 * s * ((1.0 - u) ** 1.85))
            else:
                za = max(0.86, 1.0 - 0.16 * s * (u ** 1.85))
                zb = 1.0 + 0.75 * s * ((1.0 - u) ** 1.40)
            Ma = np.array([[za, 0.0, cx_px * (1.0 - za)], [0.0, za, cy_px * (1.0 - za)]], dtype=np.float32)
            Mb = np.array([[zb, 0.0, cx_px * (1.0 - zb)], [0.0, zb, cy_px * (1.0 - zb)]], dtype=np.float32)
            rad = min(0.24, 0.18 * vel * s)
            wa = proc.warp_affine(ta, Ma, (w, h), border="reflect")
            wb = proc.warp_affine(tb, Mb, (w, h), border="reflect")
            cur = proc.blend(wa, wb, mix)
            if rad >= 0.006:
                cur = proc.radial_zoom_blur(cur, rad, samples=18)
            if vel * s > 0.42:
                cur = proc.chromatic_aberration(cur, min(0.006, 0.0038 * vel * s))
            return cur
        return tb


def process_frame_chain(
    frame: np.ndarray,
    *,
    t: float = 0.0,
    duration: float = 1.0,
    lab_chroma_scale: float = 1.0,
    glow_strength: float = 0.0,
    camera_kw: dict[str, Any] | None = None,
    color_params: dict[str, Any] | None = None,
    grade_look: str | None = None,
    grade_strength: float = 0.80,
    no_glow: bool = False,
    no_flash: bool = False,
    prev_frame: np.ndarray | None = None,
    prev_tensor=None,
    transition_kind: str | None = None,
    transition_progress: float = 0.0,
    seed: int = 0,
    processor: GPUFrameProcessor | None = None,
) -> np.ndarray:
    """Single-pass CUDA frame pipeline: Lab chroma guard + glow + camera FX + color grade/halation + transition.

    Uploads the frame to the GPU ONCE, chains all supported tensor operations
    directly on-device without intermediate CPU↔GPU copies, and downloads ONCE.
    Falls back transparently to the exact CPU path when CUDA is unavailable.
    """
    proc = processor if processor is not None else get_gpu_processor("auto")
    if not getattr(proc, "is_cuda", False):
        out = frame
        if float(lab_chroma_scale) < 0.98:
            out = proc.scale_lab_chroma(out, float(lab_chroma_scale))
        if camera_kw:
            out = apply_camera_fx(out, t=t, duration=duration, seed=seed, processor=proc, **camera_kw)
        if isinstance(color_params, dict) and color_params:
            hal_s = 0.0 if no_glow else float(color_params.get("halation") or 0.0)
            out = proc.grade_frame(
                out,
                contrast=float(color_params.get("contrast") or 0.0),
                saturation=float(color_params.get("saturation") if color_params.get("saturation") is not None else 1.0),
                gamma=float(color_params.get("gamma") if color_params.get("gamma") is not None else 1.0),
                shadow_lift=float(color_params.get("shadow_lift") or 0.0),
                highlight_rolloff=float(color_params.get("highlight_rolloff") if color_params.get("highlight_rolloff") is not None else 0.25),
                shadows_bgr=tuple(color_params.get("shadows_bgr") or (0.0, 0.0, 0.0)),
                midtones_bgr=tuple(color_params.get("midtones_bgr") or (0.0, 0.0, 0.0)),
                highlights_bgr=tuple(color_params.get("highlights_bgr") or (0.0, 0.0, 0.0)),
                bw=bool(float(color_params.get("bw_prob") or 0.0) >= 0.75),
                halation_strength=hal_s,
                vignette_strength=0.0,
                grain_strength=0.0,
                strength=float(grade_strength),
                seed=seed,
            )
        elif isinstance(grade_look, str) and grade_look in COLOR_GRADES and grade_look != "neutral":
            out = apply_grade_and_halation(
                out, look=grade_look, strength=float(grade_strength),
                no_glow=no_glow, vignette=0.0, grain=0.0, seed=seed, processor=proc,
            )
        if (prev_frame is not None and isinstance(transition_kind, str)
                and transition_kind in TRANSITION_KINDS and transition_kind not in ("cut", "hard_cut")):
            out = blend_transition(
                prev_frame, out, float(transition_progress), kind=transition_kind,
                no_flash=no_flash, no_glow=no_glow,
                use_flow=(transition_kind == "flow_dissolve"), processor=proc,
            )
        return out

    # --- Single-pass CUDA path: ONE upload, all FX + transition on GPU, ONE download ---
    h, w = frame.shape[:2]
    with proc._torch.no_grad():
        t_cur = proc.to_tensor(frame)

        if float(lab_chroma_scale) < 0.98:
            t_cur = proc.scale_lab_chroma(t_cur, float(lab_chroma_scale))

        if float(glow_strength) > 0.01:
            t_cur = proc.add_glow_tensor(t_cur, float(glow_strength))

        if camera_kw:
            ck = camera_kw
            zoom = float(ck.get("zoom", 1.0))
            punch = ck.get("punch")
            punch_strength = float(ck.get("punch_strength", 0.16))
            beats = ck.get("beats", ())
            shake_strength = float(ck.get("shake_strength", 0.0))
            whip_dir = ck.get("whip_dir")
            whip_amount = float(ck.get("whip_amount", 0.0))
            radial_blur = float(ck.get("radial_blur", 0.0))
            chroma_strength = float(ck.get("chroma_strength", 0.0))
            impact_strength = float(ck.get("impact_strength", 0.0))
            velocity = float(ck.get("velocity", 1.0))
            center = ck.get("center", (0.5, 0.5))

            eff_zoom = max(0.5, min(2.5, zoom))
            if punch in ("in", "out") and punch_strength > 1e-4:
                eff_zoom *= spring_punch_zoom(t, punch_zoom=1.0 + punch_strength, direction=punch)
            dx_n, dy_n, rot_deg, imp_env = (0.0, 0.0, 0.0, 0.0)
            if beats and (shake_strength > 1e-4 or impact_strength > 1e-4):
                dx_n, dy_n, rot_deg, imp_env = beat_impact_shake(t, beats=beats, strength=max(shake_strength, impact_strength), seed=seed)
            shift_x = dx_n * w * (1.0 if shake_strength > 1e-4 else 0.0)
            shift_y = dy_n * h * (1.0 if shake_strength > 1e-4 else 0.0)
            rot_eff = rot_deg * (1.0 if shake_strength > 1e-4 else 0.0)
            if whip_dir in _WHIP_ANGLES and whip_amount > 1e-4:
                whip_ang_deg = _WHIP_ANGLES[whip_dir][0]
                ang_rad = math.radians(whip_ang_deg)
                shift_x += math.cos(ang_rad) * whip_amount * w * 0.28
                shift_y += math.sin(ang_rad) * whip_amount * h * 0.28
            if abs(eff_zoom - 1.0) > 1e-3 or abs(shift_x) > 0.25 or abs(shift_y) > 0.25 or abs(rot_eff) > 0.05:
                cx_px = float(center[0]) * w
                cy_px = float(center[1]) * h
                mat = cv2.getRotationMatrix2D((cx_px, cy_px), rot_eff, eff_zoom)
                mat[0, 2] += shift_x
                mat[1, 2] += shift_y
                t_cur = proc.warp_affine(t_cur, mat, (w, h))
            if whip_dir in _WHIP_ANGLES and whip_amount > 0.02:
                blur_len = int(round(max(3.0, whip_amount * max(h, w) * 0.045)))
                t_cur = proc.directional_blur(t_cur, _WHIP_ANGLES[whip_dir][0], blur_len)
            eff_radial = radial_blur + (0.022 * max(0.0, velocity - 1.45)) + (0.045 * imp_env * impact_strength)
            if eff_radial > 0.005:
                t_cur = proc.radial_zoom_blur(t_cur, min(0.24, eff_radial), center=center, samples=16)
            eff_chroma = chroma_strength * max(0.35, imp_env if beats else 1.0)
            if eff_chroma > 0.001:
                t_cur = proc.chromatic_aberration(t_cur, min(0.025, eff_chroma), center=center)

        if isinstance(color_params, dict) and color_params:
            hal_s = 0.0 if no_glow else float(color_params.get("halation") or 0.0)
            t_cur = proc.grade_frame(
                t_cur,
                contrast=float(color_params.get("contrast") or 0.0),
                saturation=float(color_params.get("saturation") if color_params.get("saturation") is not None else 1.0),
                gamma=float(color_params.get("gamma") if color_params.get("gamma") is not None else 1.0),
                shadow_lift=float(color_params.get("shadow_lift") or 0.0),
                highlight_rolloff=float(color_params.get("highlight_rolloff") if color_params.get("highlight_rolloff") is not None else 0.25),
                shadows_bgr=tuple(color_params.get("shadows_bgr") or (0.0, 0.0, 0.0)),
                midtones_bgr=tuple(color_params.get("midtones_bgr") or (0.0, 0.0, 0.0)),
                highlights_bgr=tuple(color_params.get("highlights_bgr") or (0.0, 0.0, 0.0)),
                bw=bool(float(color_params.get("bw_prob") or 0.0) >= 0.75),
                halation_strength=hal_s,
                vignette_strength=0.0,
                grain_strength=0.0,
                strength=float(grade_strength),
                seed=seed,
            )
        elif isinstance(grade_look, str) and grade_look in COLOR_GRADES and grade_look != "neutral":
            spec = COLOR_GRADES[grade_look]
            hal_s = 0.0 if no_glow else float(spec.get("halation_strength", 0.0))
            t_cur = proc.grade_frame(
                t_cur,
                contrast=float(spec.get("contrast", 0.0)),
                saturation=float(spec.get("saturation", 1.0)),
                gamma=float(spec.get("gamma", 1.0)),
                shadow_lift=float(spec.get("shadow_lift", 0.0)),
                highlight_rolloff=float(spec.get("highlight_rolloff", 0.25)),
                shadows_bgr=tuple(spec.get("shadows_bgr", (0.0, 0.0, 0.0))),
                midtones_bgr=tuple(spec.get("midtones_bgr", (0.0, 0.0, 0.0))),
                highlights_bgr=tuple(spec.get("highlights_bgr", (0.0, 0.0, 0.0))),
                bw=bool(spec.get("bw", False)),
                halation_strength=hal_s,
                halation_threshold=float(spec.get("halation_threshold", 0.78)),
                halation_radius=float(spec.get("halation_radius", 14.0)),
                halation_tint_bgr=tuple(spec.get("halation_tint_bgr", (0.65, 0.85, 1.0))),
                vignette_strength=0.0,
                grain_strength=0.0,
                strength=float(grade_strength),
                seed=seed,
            )

        has_tr = (
            (prev_tensor is not None or prev_frame is not None)
            and isinstance(transition_kind, str)
            and transition_kind in TRANSITION_KINDS
            and transition_kind not in ("cut", "hard_cut")
        )
        if has_tr and transition_kind != "flow_dissolve":
            ta = prev_tensor if prev_tensor is not None else proc.to_tensor(prev_frame)
            t_cur = _blend_transition_gpu(
                proc, ta, t_cur, float(max(0.0, min(1.0, transition_progress))),
                transition_kind, no_flash=no_flash, no_glow=no_glow,
            )
            return proc.from_tensor(t_cur, single=True)

        out = proc.from_tensor(t_cur, single=True)
        if has_tr and prev_frame is not None:
            out = blend_transition(
                prev_frame, out, float(transition_progress), kind=transition_kind,
                no_flash=no_flash, no_glow=no_glow,
                use_flow=(transition_kind == "flow_dissolve"), processor=proc,
            )
        return out
