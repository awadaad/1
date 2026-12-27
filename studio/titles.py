"""Validate optional local-model titles before they enter the edit."""
import re

_URL = re.compile(r"(?i)\b(?:https?://|www\.)|[\w.+-]+@[\w.-]+\.[a-z]{2,}")
_DIGITS = re.compile(r"\d+")


def _clean(value, limit, allowed_numbers, words=None):
    if not isinstance(value, str) or any(ord(c) < 32 and c not in "\t\n\r" for c in value):
        return None
    text = " ".join(value.split())
    if not text or len(text) > limit or _URL.search(text):
        return None
    if words is not None and len(text.split()) > words:
        return None
    if any(n not in allowed_numbers for n in _DIGITS.findall(text)):
        return None
    return text


def transcript_text(analyses, limit=25):
    result = []
    for analysis in analyses or ():
        if not isinstance(analysis, dict) or not isinstance(analysis.get("sents"), list):
            continue
        for sentence in analysis["sents"]:
            text = sentence.get("text") if isinstance(sentence, dict) else None
            if isinstance(text, str) and text.strip():
                result.append(text[:180])
                if len(result) >= limit:
                    return result
    return result


def validate(reply, subject, spoken):
    """Keep independently valid fields. Numeric claims need subject or transcript text."""
    if not isinstance(reply, dict):
        return {}
    evidence = " ".join([str(subject or "")] + [str(s) for s in spoken])
    allowed_numbers = set(_DIGITS.findall(evidence))
    result = {}
    intro = _clean(reply.get("intro_words"), 40, allowed_numbers, words=4)
    title = _clean(reply.get("title"), 80, allowed_numbers)
    if intro:
        result["intro_words"] = intro
    if title:
        result["title"] = title
    tags = reply.get("hashtags")
    if isinstance(tags, list):
        valid, seen = [], set()
        for item in tags[:24]:
            if not isinstance(item, str):
                continue
            tag = item.strip().lstrip("#")
            if (not re.fullmatch(r"\w{1,30}", tag) or
                    any(n not in allowed_numbers for n in _DIGITS.findall(tag)) or tag.casefold() in seen):
                continue
            valid.append("#" + tag)
            seen.add(tag.casefold())
            if len(valid) == 6:
                break
        if valid:
            result["hashtags"] = valid
    return result


# ---------------------------------------------------------------------------
# Modern Kinetic Typography with TikTok / Instagram Reels safe-margin clamping
# ---------------------------------------------------------------------------

import functools
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# TikTok / Reels UI exclusion zones: bottom 22% (caption/audio) & right 15% (like/comment/share)
SAFE_MARGIN_BOTTOM = 0.22
SAFE_MARGIN_RIGHT = 0.15
SAFE_MARGIN_TOP = 0.08
SAFE_MARGIN_LEFT = 0.05

TITLE_STYLES: dict[str, dict] = {
    "impact": {
        "size_frac": 0.072,
        "uppercase": True,
        "stroke_frac": 0.045,
        "shadow_offset": (0.0, 0.065),
        "shadow_blur": 0.16,
        "shadow_opacity": 0.78,
        "glow_strength": 0.32,
        "glow_blur": 0.22,
        "letter_spacing": 0.03,
        "line_spacing": 1.12,
        "color_bgr": (255, 255, 255),
        "glow_bgr": (255, 245, 235),
    },
    "clean": {
        "size_frac": 0.058,
        "uppercase": False,
        "stroke_frac": 0.0,
        "shadow_offset": (0.0, 0.05),
        "shadow_blur": 0.18,
        "shadow_opacity": 0.65,
        "glow_strength": 0.15,
        "glow_blur": 0.20,
        "letter_spacing": 0.04,
        "line_spacing": 1.18,
        "color_bgr": (252, 252, 252),
        "glow_bgr": (255, 255, 255),
    },
    "cinema": {
        "size_frac": 0.052,
        "uppercase": True,
        "stroke_frac": 0.0,
        "shadow_offset": (0.0, 0.04),
        "shadow_blur": 0.15,
        "shadow_opacity": 0.60,
        "glow_strength": 0.28,
        "glow_blur": 0.28,
        "letter_spacing": 0.16,
        "line_spacing": 1.25,
        "color_bgr": (235, 246, 255),
        "glow_bgr": (195, 225, 255),
    },
    "aura": {
        "size_frac": 0.068,
        "uppercase": True,
        "stroke_frac": 0.03,
        "shadow_offset": (0.0, 0.06),
        "shadow_blur": 0.18,
        "shadow_opacity": 0.75,
        "glow_strength": 0.42,
        "glow_blur": 0.26,
        "letter_spacing": 0.06,
        "line_spacing": 1.14,
        "color_bgr": (255, 255, 255),
        "glow_bgr": (255, 220, 195),
    },
    "sports": {
        "size_frac": 0.076,
        "uppercase": True,
        "stroke_frac": 0.055,
        "shadow_offset": (0.02, 0.07),
        "shadow_blur": 0.14,
        "shadow_opacity": 0.82,
        "glow_strength": 0.26,
        "glow_blur": 0.20,
        "letter_spacing": 0.02,
        "line_spacing": 1.08,
        "color_bgr": (255, 255, 255),
        "glow_bgr": (170, 225, 255),
    },
}

_FONT_CANDIDATES = (
    # Windows bold/impact fonts
    r"C:\Windows\Fonts\impact.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\bahnschrift.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    # Linux / macOS bold fonts
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
)


@functools.lru_cache(maxsize=8)
def _resolve_bold_font_path(custom_path: str | None = None) -> str | None:
    if custom_path and Path(custom_path).is_file():
        return str(custom_path)
    windir = os.environ.get("WINDIR")
    if windir:
        for name in ("impact.ttf", "arialbd.ttf", "segoeuib.ttf", "bahnschrift.ttf"):
            p = Path(windir) / "Fonts" / name
            if p.is_file():
                return str(p)
    for cand in _FONT_CANDIDATES:
        if Path(cand).is_file():
            return cand
    return None


@functools.lru_cache(maxsize=64)
def _load_font(font_path: str | None, px: int):
    px = max(10, int(px))
    resolved = _resolve_bold_font_path(font_path)
    if resolved:
        try:
            return ImageFont.truetype(resolved, px)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


def safe_title_box(width: int, height: int, *, vertical_ui: bool = True) -> tuple[int, int, int, int]:
    """Return `(x0, y0, x1, y1)` pixel safe region keeping TikTok/Reels UI zones clear.

    When `vertical_ui=True`, strictly excludes the bottom 22% (caption/audio bar)
    and right 15% (like/comment/share buttons), plus modest top/left breathing margins.
    """
    w, h = int(width), int(height)
    if w < 4 or h < 4:
        return (0, 0, max(1, w), max(1, h))
    if vertical_ui:
        x0 = int(math.ceil(w * SAFE_MARGIN_LEFT))
        y0 = int(math.ceil(h * SAFE_MARGIN_TOP))
        x1 = int(math.floor(w * (1.0 - SAFE_MARGIN_RIGHT)))
        y1 = int(math.floor(h * (1.0 - SAFE_MARGIN_BOTTOM)))
    else:
        x0 = int(math.ceil(w * 0.05))
        y0 = int(math.ceil(h * 0.06))
        x1 = int(math.floor(w * 0.95))
        y1 = int(math.floor(h * 0.92))
    x0 = max(0, min(x0, w - 2))
    y0 = max(0, min(y0, h - 2))
    x1 = max(x0 + 2, min(x1, w))
    y1 = max(y0 + 2, min(y1, h))
    return (x0, y0, x1, y1)


def kinetic_pop_scale(
    t: float,
    duration: float,
    *,
    in_dur: float = 0.22,
    out_dur: float = 0.16,
) -> tuple[float, float]:
    """Compute `(scale, opacity)` for an AE-style spring-damped pop-in and smooth fade-out."""
    t = float(t)
    duration = max(1e-4, float(duration))
    if t < 0.0 or t > duration:
        return (1.0, 0.0)
    in_d = min(float(in_dur), duration * 0.45)
    out_d = min(float(out_dur), duration * 0.35)
    # Opacity envelope
    op_in = min(1.0, t / max(1e-4, in_d * 0.38))
    op_out = min(1.0, (duration - t) / max(1e-4, out_d))
    op_in = op_in * op_in * (3.0 - 2.0 * op_in)
    op_out = op_out * op_out * (3.0 - 2.0 * op_out)
    opacity = max(0.0, min(1.0, min(op_in, op_out)))
    # Underdamped spring pop-in: starts at 0.58, overshoots subtly to ~1.10, settles cleanly to 1.0
    if t < in_d:
        u = t / max(1e-4, in_d)
        omega = 1.45 * math.pi
        decay = math.exp(-4.2 * u)
        spring = 1.0 - decay * (math.cos(omega * u) + 0.32 * math.sin(omega * u))
        scale = 0.58 + 0.42 * spring
    elif duration - t < out_d:
        u = (duration - t) / max(1e-4, out_d)
        ease_u = u * u * (3.0 - 2.0 * u)
        scale = 0.94 + 0.06 * ease_u
    else:
        hold_u = (t - in_d) / max(1e-4, duration - in_d - out_d)
        scale = 1.0 + 0.015 * max(0.0, min(1.0, hold_u))
    return (float(scale), float(opacity))


def _measure_line_with_tracking(font, line: str, spacing_px: float) -> tuple[float, int, int]:
    if not line:
        return (0.0, 0, 1)
    dummy = ImageDraw.Draw(Image.new("L", (4, 4), 0))
    total_w = 0.0
    min_y, max_y = 0, 1
    first = True
    for i, ch in enumerate(line):
        bb = dummy.textbbox((0, 0), ch, font=font)
        if first:
            min_y, max_y = bb[1], bb[3]
            first = False
        else:
            min_y = min(min_y, bb[1])
            max_y = max(max_y, bb[3])
        adv = float(font.getlength(ch)) if hasattr(font, "getlength") else float(bb[2] - bb[0])
        total_w += adv + (spacing_px if i + 1 < len(line) else 0.0)
    return (max(1.0, total_w), int(min_y), max(int(min_y) + 1, int(max_y)))


def _wrap_lines(text: str, font, max_width: float, spacing_px: float) -> list[str]:
    raw_lines = [ln.strip() for ln in str(text).replace("\r\n", "\n").split("\n") if ln.strip()]
    if not raw_lines:
        return []
    out: list[str] = []
    for raw in raw_lines:
        words = raw.split()
        if not words:
            continue
        cur = words[0]
        for w in words[1:]:
            trial = f"{cur} {w}"
            tw, _, _ = _measure_line_with_tracking(font, trial, spacing_px)
            if tw <= max_width:
                cur = trial
            else:
                out.append(cur)
                cur = w
        out.append(cur)
    return out


def _draw_line_tracked(draw: ImageDraw.ImageDraw, x0: float, y0: float, line: str, font,
                       fill, spacing_px: float, stroke_width: int = 0, stroke_fill=None):
    x = float(x0)
    for i, ch in enumerate(line):
        kwargs = dict(font=font, fill=fill)
        if stroke_width > 0 and stroke_fill is not None:
            kwargs["stroke_width"] = stroke_width
            kwargs["stroke_fill"] = stroke_fill
        draw.text((x, y0), ch, **kwargs)
        adv = float(font.getlength(ch)) if hasattr(font, "getlength") else float(
            draw.textbbox((0, 0), ch, font=font)[2]
        )
        x += adv + (spacing_px if i + 1 < len(line) else 0.0)


def render_kinetic_title(
    frame: np.ndarray,
    text: str,
    t: float = 0.25,
    duration: float = 1.2,
    *,
    style: str = "impact",
    position: tuple[float, float] = (0.5, 0.44),
    color_bgr: tuple[int, int, int] | None = None,
    accent_bgr: tuple[int, int, int] | None = None,
    shadow_opacity: float | None = None,
    glow_strength: float | None = None,
    no_glow: bool = False,
    font_path: str | None = None,
    font_scale: float = 1.0,
    uppercase: bool | None = None,
    safe_margins: bool = True,
    return_bbox: bool = False,
):
    """Render modern kinetic impact/bold typography with soft shadow, subtle glow,
    spring pop-in animation, and strict TikTok/Reels safe-margin clamping.

    Safe margins keep bottom 22% and right 15% completely clear of critical text,
    including at peak spring overshoot. Never mutates `frame`.
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 BGR frame (H, W, 3), got {arr.shape} {arr.dtype}")
    out = arr.copy()
    h, w = out.shape[:2]
    clean_text = " ".join(str(text or "").split()) if "\n" not in str(text or "") else str(text or "").strip()
    if not clean_text:
        return (out, (0, 0, 0, 0)) if return_bbox else out

    scale, opacity = kinetic_pop_scale(t, duration)
    if opacity <= 1e-3:
        return (out, (0, 0, 0, 0)) if return_bbox else out

    spec = TITLE_STYLES.get(str(style or "impact").lower(), TITLE_STYLES["impact"])
    use_upper = spec["uppercase"] if uppercase is None else bool(uppercase)
    display_text = clean_text.upper() if use_upper else clean_text

    fill_bgr = tuple(int(max(0, min(255, c))) for c in (color_bgr or spec["color_bgr"]))
    glow_bgr = tuple(int(max(0, min(255, c))) for c in spec["glow_bgr"])
    acc_bgr = tuple(int(max(0, min(255, c))) for c in accent_bgr) if accent_bgr is not None else None
    sh_op = spec["shadow_opacity"] if shadow_opacity is None else float(max(0.0, min(1.0, shadow_opacity)))
    gl_str = 0.0 if no_glow else (spec["glow_strength"] if glow_strength is None else float(max(0.0, min(1.0, glow_strength))))

    sx0, sy0, sx1, sy1 = safe_title_box(w, h, vertical_ui=safe_margins)
    safe_w = max(8, sx1 - sx0)
    safe_h = max(8, sy1 - sy0)
    # Keep centered text optically centered while clearing the right 15% margin:
    # if position[0] is near 0.5, symmetric width around center within safe_box is 2*(sx1 - w/2) = 0.70*w.
    pos_x = float(max(0.0, min(1.0, position[0])))
    pos_y = float(max(0.0, min(1.0, position[1])))
    if safe_margins and abs(pos_x - 0.5) < 0.08:
        max_block_w = max(8.0, min(float(safe_w), 2.0 * min(w * 0.5 - sx0, sx1 - w * 0.5)))
    else:
        max_block_w = float(safe_w)
    # Account for peak spring overshoot (1.12x) so glyphs stay inside safe box at all t
    peak_scale = max(1.12, scale)
    budget_w = max(8.0, max_block_w / peak_scale)
    budget_h = max(8.0, float(safe_h) / peak_scale)

    base_dim = min(w, h) if w >= h else w
    px = max(12, int(round(base_dim * spec["size_frac"] * (1.8 if w < h else 1.2) * max(0.3, float(font_scale)))))
    px = min(px, max(12, int(budget_h * 0.85)))

    lines: list[str] = [display_text]
    font = _load_font(font_path, px)
    spacing_px = px * spec["letter_spacing"]
    line_metrics = []
    block_w = 1.0
    block_h = 1.0
    for _ in range(18):
        font = _load_font(font_path, px)
        spacing_px = px * spec["letter_spacing"]
        lines = _wrap_lines(display_text, font, budget_w, spacing_px) or [display_text]
        line_metrics = [_measure_line_with_tracking(font, ln, spacing_px) for ln in lines]
        block_w = max(m[0] for m in line_metrics)
        line_heights = [max(1, m[2] - m[1]) for m in line_metrics]
        step_h = max(1, int(round(max(line_heights) * spec["line_spacing"])))
        block_h = step_h * (len(lines) - 1) + line_heights[-1]
        if (block_w <= budget_w and block_h <= budget_h) or px <= 10:
            break
        shrink = min(budget_w / max(1.0, block_w), budget_h / max(1.0, block_h), 0.88)
        px = max(10, int(math.floor(px * shrink)))

    stroke_w = max(0, int(round(px * spec["stroke_frac"]))) if px >= 18 else 0
    pad = max(6, int(math.ceil(px * 0.45)) + stroke_w)
    cw = max(4, int(math.ceil(block_w)) + 2 * pad)
    ch = max(4, int(math.ceil(block_h)) + 2 * pad)

    # Render crisp alpha masks & colored core on tight canvas
    core_mask = Image.new("L", (cw, ch), 0)
    core_rgb = Image.new("RGB", (cw, ch), (0, 0, 0))
    d_mask = ImageDraw.Draw(core_mask)
    d_rgb = ImageDraw.Draw(core_rgb)

    line_heights = [max(1, m[2] - m[1]) for m in line_metrics]
    step_h = max(1, int(round(max(line_heights) * spec["line_spacing"])))
    cur_y = float(pad)
    fill_rgb = (fill_bgr[2], fill_bgr[1], fill_bgr[0])
    acc_rgb = (acc_bgr[2], acc_bgr[1], acc_bgr[0]) if acc_bgr is not None else fill_rgb
    for idx, (ln, (lw, min_y, _)) in enumerate(zip(lines, line_metrics)):
        lx = pad + (block_w - lw) * 0.5
        ly = cur_y - min_y
        use_rgb = acc_rgb if (acc_bgr is not None and len(lines) > 1 and idx == len(lines) - 1) else fill_rgb
        _draw_line_tracked(d_mask, lx, ly, ln, font, 255, spacing_px, stroke_width=stroke_w, stroke_fill=255)
        _draw_line_tracked(d_rgb, lx, ly, ln, font, use_rgb, spacing_px, stroke_width=stroke_w, stroke_fill=(12, 12, 12))
        cur_y += step_h

    core_a = np.asarray(core_mask, dtype=np.float32) * (1.0 / 255.0)
    core_bgr_img = np.asarray(core_rgb, dtype=np.float32)[..., ::-1]  # RGB -> BGR

    # Soft drop shadow
    sh_blur_r = max(1.0, px * spec["shadow_blur"])
    sh_img = core_mask.filter(ImageFilter.GaussianBlur(radius=sh_blur_r))
    shadow_a = np.asarray(sh_img, dtype=np.float32) * (sh_op / 255.0)
    sh_dx = int(round(px * spec["shadow_offset"][0]))
    sh_dy = int(round(px * spec["shadow_offset"][1]))
    if sh_dx != 0 or sh_dy != 0:
        M_sh = np.array([[1.0, 0.0, float(sh_dx)], [0.0, 1.0, float(sh_dy)]], dtype=np.float32)
        shadow_a = cv2.warpAffine(shadow_a, M_sh, (cw, ch), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # Subtle outer glow
    if gl_str > 1e-4:
        gl_blur_r = max(1.2, px * spec["glow_blur"])
        gl_img = core_mask.filter(ImageFilter.GaussianBlur(radius=gl_blur_r))
        glow_a = np.asarray(gl_img, dtype=np.float32) * (gl_str / 255.0)
    else:
        glow_a = None

    # Apply kinetic pop-in scale cleanly
    if abs(scale - 1.0) > 1e-3:
        nw = max(2, int(round(cw * scale)))
        nh = max(2, int(round(ch * scale)))
        interp = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
        core_a = cv2.resize(core_a, (nw, nh), interpolation=interp)
        core_bgr_img = cv2.resize(core_bgr_img, (nw, nh), interpolation=interp)
        shadow_a = cv2.resize(shadow_a, (nw, nh), interpolation=interp)
        if glow_a is not None:
            glow_a = cv2.resize(glow_a, (nw, nh), interpolation=interp)
        cw, ch = nw, nh

    # Find exact tight core glyph bounds inside the scaled canvas
    gy, gx = np.where(core_a > 0.15)
    if len(gx) == 0:
        return (out, (0, 0, 0, 0)) if return_bbox else out
    gx0, gx1 = int(gx.min()), int(gx.max()) + 1
    gy0, gy1 = int(gy.min()), int(gy.max()) + 1
    gw = gx1 - gx0
    gh = gy1 - gy0

    # If even after scaling, core exceeds safe box (e.g. tiny frame), shrink proportionally to fit
    if safe_margins and (gw > safe_w or gh > safe_h):
        fit_s = min(safe_w / max(1, gw), safe_h / max(1, gh))
        nw = max(2, int(math.floor(cw * fit_s)))
        nh = max(2, int(math.floor(ch * fit_s)))
        core_a = cv2.resize(core_a, (nw, nh), interpolation=cv2.INTER_AREA)
        core_bgr_img = cv2.resize(core_bgr_img, (nw, nh), interpolation=cv2.INTER_AREA)
        shadow_a = cv2.resize(shadow_a, (nw, nh), interpolation=cv2.INTER_AREA)
        if glow_a is not None:
            glow_a = cv2.resize(glow_a, (nw, nh), interpolation=cv2.INTER_AREA)
        cw, ch = nw, nh
        gy, gx = np.where(core_a > 0.15)
        if len(gx) == 0:
            return (out, (0, 0, 0, 0)) if return_bbox else out
        gx0, gx1 = int(gx.min()), int(gx.max()) + 1
        gy0, gy1 = int(gy.min()), int(gy.max()) + 1
        gw, gh = gx1 - gx0, gy1 - gy0

    # Target top-left of core glyph box on output frame, strictly clamped to safe_box
    core_cx_target = pos_x * w
    core_cy_target = pos_y * h
    dst_gx0 = int(round(core_cx_target - gw * 0.5))
    dst_gy0 = int(round(core_cy_target - gh * 0.5))
    if safe_margins:
        dst_gx0 = max(sx0, min(sx1 - gw, dst_gx0))
        dst_gy0 = max(sy0, min(sy1 - gh, dst_gy0))
    else:
        dst_gx0 = max(0, min(w - gw, dst_gx0))
        dst_gy0 = max(0, min(h - gh, dst_gy0))

    # Canvas origin on destination frame
    ox = dst_gx0 - gx0
    oy = dst_gy0 - gy0

    # Intersection of canvas with frame
    fx0 = max(0, ox)
    fy0 = max(0, oy)
    fx1 = min(w, ox + cw)
    fy1 = min(h, oy + ch)
    if fx1 <= fx0 or fy1 <= fy0:
        return (out, (0, 0, 0, 0)) if return_bbox else out

    cx0, cy0 = fx0 - ox, fy0 - oy
    cx1, cy1 = cx0 + (fx1 - fx0), cy0 + (fy1 - fy0)

    roi = out[fy0:fy1, fx0:fx1].astype(np.float32)
    sa = (shadow_a[cy0:cy1, cx0:cx1] * opacity)[..., None]
    ca = (core_a[cy0:cy1, cx0:cx1] * opacity)[..., None]
    cb = core_bgr_img[cy0:cy1, cx0:cx1]

    # 1. Soft drop shadow (darkens backdrop cleanly)
    roi = roi * (1.0 - sa)
    # 2. Subtle outer glow (screen-like additive lift, never harsh blowout)
    if glow_a is not None:
        ga = (glow_a[cy0:cy1, cx0:cx1] * opacity)[..., None]
        gcol = np.array(glow_bgr, dtype=np.float32).reshape(1, 1, 3)
        roi = 255.0 - (255.0 - roi) * (1.0 - np.clip(ga * (gcol / 255.0), 0.0, 0.75))
    # 3. Crisp text core over shadow/glow
    roi = roi * (1.0 - ca) + cb * ca
    out[fy0:fy1, fx0:fx1] = np.clip(np.rint(roi), 0, 255).astype(np.uint8)

    bbox = (dst_gx0, dst_gy0, dst_gx0 + gw, dst_gy0 + gh)
    return (out, bbox) if return_bbox else out
