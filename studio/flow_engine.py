"""Motion-flow choreography, Twixtor optical-flow interpolation, depth layering, and source cleanliness.

Designed to close the quality gap between automated montage cutting and top
human After Effects / CapCut Pro short-form editors:
  - Optical-flow motion direction analysis & action-peak beat-drop alignment
  - Silky-smooth bidirectional optical-flow intermediate frame synthesis (Twixtor ramps)
  - Foreground/background depth layering (text behind subject, background blur/dim, rim glow)
  - Source cleanliness scoring (rejecting blurry, letterboxed, watermark-cluttered clips)
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import cv2
import numpy as np


FLOW_TO_WHIP = {
    "right": "whip_right",
    "left": "whip_left",
    "up": "whip_up",
    "down": "whip_down",
}


def _create_dis_flow():
    """Fast Dense Inverse Search optical flow when available in OpenCV."""
    try:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        dis.setFinestScale(2)
        return dis
    except (AttributeError, cv2.error):
        return None


def compute_optical_flow(gray_a: np.ndarray, gray_b: np.ndarray) -> np.ndarray:
    """Compute dense optical flow (H, W, 2) float32 from gray_a -> gray_b."""
    dis = _create_dis_flow()
    if dis is not None:
        try:
            return dis.calc(gray_a, gray_b, None).astype(np.float32, copy=False)
        except cv2.error:
            pass
    return cv2.calcOpticalFlowFarneback(
        gray_a, gray_b, None,
        pyr_scale=0.5, levels=3, winsize=13,
        iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
    ).astype(np.float32, copy=False)


def measure_clip_motion_vector(
    frames: Sequence[np.ndarray],
    *,
    sample_dt: float = 0.25,
    start_s: float = 0.0,
) -> dict[str, Any]:
    """Measure dominant optical-flow direction and exact action-peak timestamp.

    Parameters
    ----------
    frames : sequence of BGR/gray uint8 frames sampled across a clip window.
    sample_dt : seconds between consecutive frames.
    start_s : timestamp of frames[0] inside the source clip.

    Returns
    -------
    dict with ``dx``, ``dy``, ``angle_deg``, ``magnitude``, ``flow_dir``
    (``"left"|"right"|"up"|"down"|"zoom_in"|"static"``), ``action_peak_s``,
    ``peak_strength``, and ``motion_curve``.
    """
    if not frames or len(frames) < 2:
        return {
            "dx": 0.0,
            "dy": 0.0,
            "angle_deg": 0.0,
            "magnitude": 0.0,
            "flow_dir": "static",
            "action_peak_s": float(start_s),
            "peak_strength": 0.0,
            "motion_curve": [],
        }

    small_grays = []
    for f in frames:
        if f is None or getattr(f, "size", 0) == 0:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
        small_grays.append(cv2.resize(g, (96, 54), interpolation=cv2.INTER_AREA))

    if len(small_grays) < 2:
        return {
            "dx": 0.0,
            "dy": 0.0,
            "angle_deg": 0.0,
            "magnitude": 0.0,
            "flow_dir": "static",
            "action_peak_s": float(start_s),
            "peak_strength": 0.0,
            "motion_curve": [],
        }

    dxs: list[float] = []
    dys: list[float] = []
    mags: list[float] = []
    divs: list[float] = []
    yy, xx = np.mgrid[0:54, 0:96].astype(np.float32)
    rx = (xx - 47.5) / 48.0
    ry = (yy - 26.5) / 27.0

    for a, b in zip(small_grays[:-1], small_grays[1:]):
        flow = compute_optical_flow(a, b)
        fx, fy = flow[..., 0], flow[..., 1]
        mag = np.sqrt(fx * fx + fy * fy)
        dxs.append(float(np.median(fx)))
        dys.append(float(np.median(fy)))
        mags.append(float(np.percentile(mag, 85)))
        # Radial divergence detects zoom-in / rush-forward motion
        radial = float(np.mean(fx * rx + fy * ry))
        divs.append(radial)

    dx = float(np.median(dxs))
    dy = float(np.median(dys))
    mag_med = float(np.median(mags))
    div_med = float(np.median(divs))
    trans_mag = math.hypot(dx, dy)
    angle_deg = math.degrees(math.atan2(dy, dx)) if trans_mag > 1e-4 else 0.0

    if trans_mag < 0.35 and abs(div_med) < 0.25:
        flow_dir = "static"
    elif div_med > 0.45 and div_med > trans_mag * 0.85:
        flow_dir = "zoom_in"
    elif abs(dx) >= abs(dy):
        flow_dir = "right" if dx > 0 else "left"
    else:
        flow_dir = "down" if dy > 0 else "up"

    # Peak action = highest motion spike + acceleration surge (punch/goal/turn/reveal)
    m_arr = np.asarray(mags, dtype=np.float32)
    accel = np.diff(m_arr, prepend=m_arr[0])
    action_score = m_arr + 0.55 * np.maximum(0.0, accel)
    peak_idx = int(np.argmax(action_score))
    action_peak_s = float(start_s) + (peak_idx + 0.5) * float(sample_dt)

    return {
        "dx": round(dx, 4),
        "dy": round(dy, 4),
        "angle_deg": round(angle_deg, 2),
        "magnitude": round(mag_med, 4),
        "flow_dir": flow_dir,
        "action_peak_s": round(action_peak_s, 4),
        "peak_strength": round(float(action_score[peak_idx]), 4),
        "motion_curve": [round(float(x), 4) for x in mags],
    }


def _analysis_action_peak(an: dict[str, Any], s: float, span: float, step: float = 0.25) -> tuple[float | None, float]:
    """Locate the strongest motion-acceleration peak inside an analyzed clip window."""
    mot = an.get("motion")
    if mot is None or len(mot) < 2:
        return None, 0.0
    arr = np.asarray(mot, dtype=np.float32)
    lo = max(0, int(math.floor(s / step)))
    hi = min(len(arr), max(lo + 2, int(math.ceil((s + span) / step))))
    seg = arr[lo:hi]
    if len(seg) < 2:
        return None, 0.0
    accel = np.diff(seg, prepend=seg[0])
    score = seg + 0.6 * np.maximum(0.0, accel)
    idx = int(np.argmax(score))
    peak_val = float(score[idx])
    baseline = float(np.median(seg)) + 1e-4
    if peak_val < baseline * 1.15:
        return None, 0.0
    return float((lo + idx + 0.5) * step), peak_val


def sequence_shots_by_flow(
    plan: list[dict[str, Any]],
    ans: Sequence[dict[str, Any]],
    *,
    step: float = 0.25,
    max_nudge_s: float = 0.45,
) -> dict[str, Any]:
    """Align action peaks to drop/climax beats and match whip transitions to real flow.

    Strictly preserves verified story anchors, templates, dialogue shots, and
    source bounds (never pushes ``s`` out of ``[0, dur - span]`` or across a
    detected internal scene cut).
    """
    if not plan or not ans:
        return {"peaks_aligned": 0, "flows_matched": 0}

    peaks_aligned = 0
    flows_matched = 0

    for i, p in enumerate(plan):
        if p.get("card") or p.get("dialogue") or p.get("story_target") or p.get("tmpl"):
            continue
        si = p.get("src")
        if not isinstance(si, int) or not (0 <= si < len(ans)):
            continue
        an = ans[si]
        dur = float(an.get("dur") or 0.0)
        s = float(p.get("s") or 0.0)
        span = float(p.get("span") or p.get("dur") or 0.5)
        if dur <= span + 0.05:
            continue

        # 1. Align action peak to shot entry on drop / climax / accent shots
        phase = str(p.get("story_phase") or p.get("phase") or "").lower()
        is_impact_slot = bool(p.get("is_drop") or phase in ("drop", "climax", "cascade") or p.get("_strong_hit"))
        if is_impact_slot:
            # Search slightly wider window around current s to pull a crisp action peak onto the cut/drop
            search_lo = max(0.0, s - max_nudge_s)
            search_span = min(dur - search_lo, span + max_nudge_s)
            peak_t, strength = _analysis_action_peak(an, search_lo, search_span, step=step)
            if peak_t is not None and strength > 0.0:
                # Target: action peak lands ~0.08s after the beat cut for crisp percussive feel
                desired_s = peak_t - min(0.08, span * 0.18)
                nudge = desired_s - s
                if abs(nudge) <= max_nudge_s and 0.0 <= desired_s <= dur - span - 0.02:
                    # Guard against crossing internal source scene cuts or bad identity windows
                    cuts = an.get("cut_times") or ()
                    crosses_cut = any(desired_s + 0.04 < ct < desired_s + span - 0.04 for ct in cuts)
                    needs_id = bool(an.get("needs_id"))
                    id_ok = True
                    if needs_id and an.get("main") is not None:
                        b0 = max(0, int(desired_s / step))
                        b1 = min(len(an["main"]), max(b0 + 1, int((desired_s + span) / step)))
                        id_ok = bool(np.any(an["main"][b0:b1]))
                    if not crosses_cut and id_ok:
                        p["s"] = round(desired_s, 4)
                        p["action_peak_aligned"] = True
                        peaks_aligned += 1

        # 2. Match whip-pan transition direction to measured optical-flow / pan direction
        tr_in = str(p.get("transition_in") or "")
        if i > 0 and tr_in.startswith("whip_"):
            prev_p = plan[i - 1]
            prev_si = prev_p.get("src")
            flow_dir = None
            if isinstance(prev_si, int) and 0 <= prev_si < len(ans):
                flow_dir = (ans[prev_si].get("flow_meta") or {}).get("flow_dir")
            if not flow_dir:
                flow_dir = (an.get("flow_meta") or {}).get("flow_dir")
            mapped = FLOW_TO_WHIP.get(str(flow_dir or ""))
            if mapped and mapped != tr_in:
                p["transition_in"] = mapped
                p["flow_matched"] = True
                flows_matched += 1
            elif mapped:
                p["flow_matched"] = True
                flows_matched += 1

    return {"peaks_aligned": peaks_aligned, "flows_matched": flows_matched}


def interpolate_velocity_frame(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    frac: float,
    *,
    use_flow: bool = True,
    max_flow_dim: int = 320,
) -> np.ndarray:
    """Twixtor-style silky-smooth intermediate frame synthesis at t = frac in [0, 1].

    Uses bidirectional dense optical flow (DISOpticalFlow / Farneback) computed
    at a fast proxy scale, upscaled cleanly to full resolution, and warped in
    both directions with linear blend so slow-motion speed ramps glide instead
    of duplicating choppy source frames.
    """
    alpha = float(max(0.0, min(1.0, frac)))
    if alpha <= 0.02 or frame_b is None:
        return frame_a
    if alpha >= 0.98 or frame_a is None:
        return frame_b
    if frame_a.shape != frame_b.shape:
        frame_b = cv2.resize(frame_b, (frame_a.shape[1], frame_a.shape[0]), interpolation=cv2.INTER_LINEAR)

    if not use_flow:
        return cv2.addWeighted(frame_a, 1.0 - alpha, frame_b, alpha, 0.0)

    h, w = frame_a.shape[:2]
    scale = min(1.0, float(max_flow_dim) / max(1, max(h, w)))
    sw = max(32, int(round(w * scale)) // 2 * 2)
    sh = max(32, int(round(h * scale)) // 2 * 2)

    ga = cv2.cvtColor(cv2.resize(frame_a, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(frame_b, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    # Guard against scene cuts where optical flow would smear unrelated images
    mad = float(np.mean(np.abs(ga.astype(np.float32) - gb.astype(np.float32))))
    if mad > 48.0:
        return cv2.addWeighted(frame_a, 1.0 - alpha, frame_b, alpha, 0.0)

    flow_ab = compute_optical_flow(ga, gb)
    flow_ba = compute_optical_flow(gb, ga)

    if sw != w or sh != h:
        flow_ab = cv2.resize(flow_ab, (w, h), interpolation=cv2.INTER_LINEAR)
        flow_ba = cv2.resize(flow_ba, (w, h), interpolation=cv2.INTER_LINEAR)
        flow_ab[..., 0] *= float(w) / sw
        flow_ab[..., 1] *= float(h) / sh
        flow_ba[..., 0] *= float(w) / sw
        flow_ba[..., 1] *= float(h) / sh

    grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
    # Backward warp frame_a forward by alpha and frame_b backward by (1 - alpha)
    map_a_x = grid_x - alpha * flow_ab[..., 0]
    map_a_y = grid_y - alpha * flow_ab[..., 1]
    map_b_x = grid_x - (1.0 - alpha) * flow_ba[..., 0]
    map_b_y = grid_y - (1.0 - alpha) * flow_ba[..., 1]

    warped_a = cv2.remap(frame_a, map_a_x, map_a_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    warped_b = cv2.remap(frame_b, map_b_x, map_b_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return cv2.addWeighted(warped_a, 1.0 - alpha, warped_b, alpha, 0.0)


def estimate_foreground_mask(
    frame: np.ndarray,
    *,
    face_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray | None:
    """Estimate a soft foreground subject alpha mask (H, W) float32 in [0, 1].

    Uses an explicit ``face_box`` (normalized x0, y0, x1, y1) expanded into an
    upper-body portrait ellipse combined with local saliency contrast when full
    neural matting weights are not provisioned. Returns ``None`` if no subject
    prior is available so callers never corrupt arbitrary non-portrait frames.
    """
    if frame is None or frame.ndim != 3 or face_box is None:
        return None
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in face_box]
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        return None
    cx = 0.5 * (x0 + x1) * w
    cy = 0.5 * (y0 + y1) * h
    fw = (x1 - x0) * w
    fh = (y1 - y0) * h
    if fw < 8 or fh < 8:
        return None

    mask = np.zeros((h, w), dtype=np.float32)
    # Head oval + expanded torso below head
    cv2.ellipse(mask, (int(cx), int(cy)), (int(fw * 0.72), int(fh * 0.80)), 0, 0, 360, 1.0, -1)
    cv2.ellipse(mask, (int(cx), int(cy + fh * 1.45)), (int(fw * 1.55), int(fh * 1.75)), 0, 0, 360, 1.0, -1)
    k = max(5, int(min(h, w) * 0.04) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    return np.clip(mask, 0.0, 1.0)


def apply_subject_depth_layer(
    frame: np.ndarray,
    mask: np.ndarray | None,
    *,
    title_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    bg_blur: float = 0.0,
    bg_dim: float = 0.0,
    rim_glow: float = 0.0,
    rim_color_bgr: tuple[float, float, float] = (235.0, 220.0, 200.0),
    no_glow: bool = False,
    processor=None,
) -> np.ndarray:
    """Composite background depth blur/dim, behind-subject text, and rim-glow.

    When ``mask`` is None or nearly empty/full, applies ``title_fn`` normally on
    top and returns cleanly without distorting the frame.
    """
    if frame is None or frame.ndim != 3:
        return frame
    h, w = frame.shape[:2]
    if mask is None:
        return title_fn(frame) if callable(title_fn) else frame

    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    if float(m.max()) > 1.5:
        m = m / 255.0
    m = np.clip(m, 0.0, 1.0)

    fg_cov = float(np.mean(m > 0.5))
    if fg_cov < 0.02 or fg_cov > 0.94:
        return title_fn(frame) if callable(title_fn) else frame

    bg = frame.copy()
    if bg_blur > 0.25:
        if processor is not None:
            bg = processor.gaussian_blur(bg, sigma=float(bg_blur))
        else:
            k = max(3, int(round(bg_blur * 4.0)) | 1)
            bg = cv2.GaussianBlur(bg, (k, k), float(bg_blur))
    if bg_dim > 0.01:
        gain = max(0.25, 1.0 - float(min(0.65, bg_dim)))
        bg = np.clip(bg.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)

    # Render kinetic title BEHIND the foreground subject
    if callable(title_fn):
        bg = title_fn(bg)

    alpha = m[..., None]
    out_f = frame.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)

    if rim_glow > 0.01 and not no_glow:
        k_e = max(5, int(min(h, w) * 0.025) | 1)
        dil = cv2.dilate(m, np.ones((k_e, k_e), np.uint8))
        ring = np.clip(dil - m, 0.0, 1.0)
        ring = cv2.GaussianBlur(ring, (k_e | 1, k_e | 1), 0)
        col = np.asarray(rim_color_bgr, dtype=np.float32).reshape(1, 1, 3)
        out_f = np.clip(out_f + ring[..., None] * col * float(min(0.65, rim_glow)), 0.0, 255.0)

    return np.clip(out_f, 0.0, 255.0).astype(np.uint8)


def score_source_cleanliness(frame: np.ndarray) -> dict[str, Any]:
    """Rate raw source visual quality (0..1) to reject blurry/letterboxed/re-encoded reposts.

    Returns ``{score, sharpness, bar_ratio, watermark_clutter, resolution_ok, issues}``.
    """
    if frame is None or frame.ndim != 3 or frame.size == 0:
        return {"score": 0.0, "sharpness": 0.0, "bar_ratio": 1.0, "watermark_clutter": 0.0,
                "resolution_ok": False, "issues": ["empty frame"]}

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 1. Black letterbox / pillarbox bars
    row_means = gray.mean(axis=1)
    col_means = gray.mean(axis=0)
    dark_rows = float(np.mean(row_means < 12.0))
    dark_cols = float(np.mean(col_means < 12.0))
    bar_ratio = max(dark_rows, dark_cols)

    # Crop out detected black bars before measuring sharpness so hard bar edges
    # don't masquerade as sharp video detail.
    active_r = np.where(row_means >= 12.0)[0]
    active_c = np.where(col_means >= 12.0)[0]
    if len(active_r) >= 16 and len(active_c) >= 16:
        y0, y1 = int(active_r[0]), int(active_r[-1]) + 1
        x0, x1 = int(active_c[0]), int(active_c[-1]) + 1
        margin_y = min(6, max(0, (y1 - y0) // 12))
        margin_x = min(6, max(0, (x1 - x0) // 12))
        interior = gray[y0 + margin_y: max(y0 + margin_y + 8, y1 - margin_y),
                        x0 + margin_x: max(x0 + margin_x + 8, x1 - margin_x)]
    else:
        interior = gray

    # 2. Sharpness inside active interior region (Laplacian variance normalized to 320w)
    ih, iw = interior.shape[:2]
    proxy_int = cv2.resize(interior, (320, max(32, int(round(320 * ih / max(1, iw))))), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(proxy_int, cv2.CV_64F).var())
    sharpness = float(min(1.0, lap_var / 180.0))

    proxy = cv2.resize(gray, (320, max(64, int(round(320 * h / max(1, w))))), interpolation=cv2.INTER_AREA)

    # 3. Corner watermark clutter (bright high-edge density in top/bottom corners typical of TikTok/IG watermarks)
    ph, pw = proxy.shape
    ch, cw = max(8, ph // 6), max(12, pw // 4)
    corners = (proxy[:ch, :cw], proxy[:ch, -cw:], proxy[-ch:, :cw], proxy[-ch:, -cw:])
    center = proxy[ph // 4: 3 * ph // 4, pw // 4: 3 * pw // 4]
    center_edge = float(np.mean(cv2.Canny(center, 80, 180) > 0)) + 1e-4
    corner_edges = [float(np.mean(cv2.Canny(c, 80, 180) > 0)) for c in corners]
    max_corner = max(corner_edges)
    watermark_clutter = float(np.clip((max_corner / max(center_edge, 0.05) - 1.6) / 3.0, 0.0, 1.0))

    resolution_ok = min(h, w) >= 540
    res_score = min(1.0, min(h, w) / 720.0)

    issues: list[str] = []
    if not resolution_ok:
        issues.append("low_resolution")
    if sharpness < 0.22:
        issues.append("blurry_source")
    if bar_ratio > 0.22:
        issues.append("heavy_letterbox_bars")
    if watermark_clutter > 0.45:
        issues.append("corner_watermark_clutter")

    score = (
        0.42 * sharpness
        + 0.28 * res_score
        + 0.20 * max(0.0, 1.0 - bar_ratio * 2.2)
        + 0.10 * (1.0 - watermark_clutter)
    )
    return {
        "score": round(float(np.clip(score, 0.0, 1.0)), 4),
        "sharpness": round(sharpness, 4),
        "bar_ratio": round(bar_ratio, 4),
        "watermark_clutter": round(watermark_clutter, 4),
        "resolution_ok": resolution_ok,
        "issues": issues,
    }
