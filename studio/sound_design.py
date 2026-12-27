"""Pro short-form edit sound design, synthesis, intelligent SFX placement, and mastering.

All synthesis and mastering primitives operate on 48 kHz stereo float32 PCM arrays
of shape ``(N, 2)`` (with support for arbitrary positive sample rates).
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import bilinear, butter, resample_poly, sosfilt, sosfiltfilt


DEFAULT_SR = 48000

_STYLE_ALIASES = {
    "cinematic": "cinematic",
    "cinematic_emotional": "cinematic",
    "emotional": "cinematic",
    "sad": "cinematic",
    "smooth": "cinematic",
    "calm": "cinematic",
    "minimal": "cinematic",
    "kinetic_minimal": "cinematic",
    "dark": "dark_aura",
    "aura": "dark_aura",
    "dark_aura": "dark_aura",
    "moody": "dark_aura",
    "car": "dark_aura",
    "automotive": "dark_aura",
    "automotive_ramp": "dark_aura",
    "phonk": "hard_phonk",
    "hard": "hard_phonk",
    "hard_phonk": "hard_phonk",
    "sports": "hard_phonk",
    "sports_hype": "hard_phonk",
    "aggressive": "hard_phonk",
    "velocity": "velocity_flow",
    "velocity_flow": "velocity_flow",
    "flow": "velocity_flow",
    "trap": "velocity_flow",
    "hype": "velocity_flow",
}


def _make_rng(rng=None, default_seed: int = 0) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    return np.random.default_rng(default_seed)


def _normalize_sfx_style(style: str | None) -> str:
    key = (style or "cinematic").strip().lower().replace("-", "_").replace(" ", "_")
    return _STYLE_ALIASES.get(key, "cinematic")


def _as_stereo_f32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.ndim == 2 and arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.ndim == 2 and arr.shape[1] > 2:
        arr = arr[:, :2]
    elif arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected 1D or stereo 2D audio array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _constant_power_pan(pan: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Constant-power stereo pan law: pan in [-1 (left), +1 (right)]."""
    p = np.clip(np.asarray(pan, dtype=np.float64), -1.0, 1.0)
    angle = (p + 1.0) * (0.25 * math.pi)
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def _edge_fade(x: np.ndarray, fade_in_s: float = 0.003, fade_out_s: float = 0.004, sr: int = DEFAULT_SR) -> np.ndarray:
    n = len(x)
    if n == 0:
        return x
    y = x.copy()
    fi = min(n // 2, max(1, int(round(fade_in_s * sr)))) if fade_in_s > 0 else 0
    fo = min(n - fi, max(1, int(round(fade_out_s * sr)))) if fade_out_s > 0 else 0
    if fi > 1:
        ramp = np.linspace(0.0, 1.0, fi, dtype=np.float32)
        y[:fi] *= ramp[:, None] if y.ndim == 2 else ramp
    if fo > 1:
        ramp = np.linspace(1.0, 0.0, fo, dtype=np.float32)
        y[-fo:] *= ramp[:, None] if y.ndim == 2 else ramp
    return y


def _multiband_sweep_bp(
    signal: np.ndarray,
    fc_curve: np.ndarray,
    sr: int,
    f_min: float = 180.0,
    f_max: float = 11000.0,
    n_bands: int = 8,
    q_oct: float = 0.75,
) -> np.ndarray:
    """Fast vectorized time-varying bandpass sweep via log-spaced SOS band crossfade."""
    n = len(signal)
    if n < 16:
        return signal.astype(np.float32)
    nyq = 0.5 * sr
    hi_lim = min(f_max, nyq * 0.88)
    lo_lim = max(40.0, min(f_min, hi_lim * 0.25))
    centers = np.geomspace(lo_lim, hi_lim, n_bands)
    log_c = np.log2(centers)
    log_fc = np.log2(np.clip(fc_curve, lo_lim, hi_lim))
    # Map target frequency into continuous band index [0, n_bands - 1]
    u = np.interp(log_fc, log_c, np.arange(n_bands, dtype=np.float64))

    out = np.zeros(n, dtype=np.float64)
    half_bw = 2.0 ** (0.5 * q_oct)
    for k, fc in enumerate(centers):
        w = np.maximum(0.0, 1.0 - np.abs(u - k))
        if not np.any(w > 1e-4):
            continue
        # Raised-cosine smoothing on crossfade weight for silky transitions
        w = 0.5 - 0.5 * np.cos(math.pi * w)
        f_lo = max(25.0, fc / half_bw)
        f_hi = min(nyq * 0.96, fc * half_bw)
        if f_lo >= f_hi * 0.95:
            continue
        sos = butter(2, [f_lo / nyq, f_hi / nyq], btype="band", output="sos")
        band = sosfilt(sos, signal)
        rms = float(np.sqrt(np.mean(band * band)) + 1e-9)
        out += (band / rms) * w
    return out.astype(np.float32)


# -----------------------------------------------------------------------------
# Pro Edit SFX Synthesizers
# -----------------------------------------------------------------------------

def synth_riser(
    duration_s: float,
    sr: int = DEFAULT_SR,
    style: str = "cinematic",
    rng=None,
) -> np.ndarray:
    """Synthesize a rising tension sweep + sub-pitch swell leading into a drop.

    Returns a stereo ``float32`` array of shape ``(round(duration_s * sr), 2)``.
    """
    duration_s = float(duration_s)
    if not math.isfinite(duration_s) or duration_s <= 0.0 or sr <= 0:
        raise ValueError("duration_s and sr must be positive finite numbers")
    n = max(1, int(round(duration_s * sr)))
    if n < 16:
        return np.zeros((n, 2), dtype=np.float32)

    gen = _make_rng(rng, default_seed=101)
    st = _normalize_sfx_style(style)
    q = np.linspace(0.0, 1.0, n, dtype=np.float64)

    # Style-specific tonal & noise voicing
    if st == "hard_phonk":
        f_start, f_end = 110.0, 1180.0
        n_lo, n_hi = 350.0, 12500.0
        sub_lo, sub_hi = 42.0, 92.0
        curve_pow = 2.4
        noise_mix, tone_mix, sub_mix = 0.65, 0.35, 0.45
        drive = 2.0
        swirl_hz = 2.2
    elif st == "dark_aura":
        f_start, f_end = 65.0, 440.0
        n_lo, n_hi = 220.0, 7200.0
        sub_lo, sub_hi = 36.0, 76.0
        curve_pow = 2.0
        noise_mix, tone_mix, sub_mix = 0.55, 0.35, 0.55
        drive = 1.6
        swirl_hz = 1.1
    elif st == "velocity_flow":
        f_start, f_end = 160.0, 1650.0
        n_lo, n_hi = 420.0, 13500.0
        sub_lo, sub_hi = 46.0, 105.0
        curve_pow = 2.3
        noise_mix, tone_mix, sub_mix = 0.62, 0.38, 0.38
        drive = 1.4
        swirl_hz = 3.0
    else:  # cinematic
        f_start, f_end = 110.0, 880.0
        n_lo, n_hi = 260.0, 10500.0
        sub_lo, sub_hi = 40.0, 82.0
        curve_pow = 2.1
        noise_mix, tone_mix, sub_mix = 0.58, 0.36, 0.48
        drive = 1.3
        swirl_hz = 1.5

    # Stereo decorrelated filtered noise sweeps
    fc_curve = n_lo * ((n_hi / n_lo) ** (q ** 1.25))
    noise_l = _multiband_sweep_bp(gen.standard_normal(n), fc_curve, sr, f_min=n_lo * 0.8, f_max=n_hi, n_bands=8)
    noise_r = _multiband_sweep_bp(gen.standard_normal(n), fc_curve, sr, f_min=n_lo * 0.8, f_max=n_hi, n_bands=8)
    n_peak = max(float(np.abs(noise_l).max()), float(np.abs(noise_r).max()), 1e-9)
    noise_l = noise_l / n_peak
    noise_r = noise_r / n_peak

    # Harmonic pitch-rising synth (root + 5th + slight detuned stereo twin)
    f_tone = f_start * ((f_end / f_start) ** (q ** 1.35))
    ph_l = 2.0 * math.pi * np.cumsum(f_tone * 0.997) / sr
    ph_r = 2.0 * math.pi * np.cumsum(f_tone * 1.003) / sr
    tone_l = 0.65 * np.sin(ph_l) + 0.25 * np.sin(1.5 * ph_l) + 0.10 * np.sin(2.0 * ph_l)
    tone_r = 0.65 * np.sin(ph_r) + 0.25 * np.sin(1.5 * ph_r) + 0.10 * np.sin(2.0 * ph_r)

    # Mono sub-pitch swell (tight low end that locks into the drop)
    f_sub = sub_lo + (sub_hi - sub_lo) * (q ** 1.8)
    sub = np.sin(2.0 * math.pi * np.cumsum(f_sub) / sr)

    # Smooth rising amplitude envelope peaking right before the cut
    env = (0.04 + 0.96 * (q ** curve_pow)).astype(np.float64)
    # Gentle rhythmic shimmer on velocity/phonk styles in the last 40%
    if st in ("velocity_flow", "hard_phonk"):
        shimmer = 1.0 - 0.14 * (q ** 2) * (0.5 - 0.5 * np.cos(2.0 * math.pi * (8.0 + 10.0 * q) * q * duration_s))
        env = env * shimmer

    # Subtle stereo swirl
    pan_l, pan_r = _constant_power_pan(0.32 * np.sin(2.0 * math.pi * swirl_hz * q) * (0.3 + 0.7 * q))

    left = (noise_mix * noise_l * (0.2 + 0.8 * q) + tone_mix * tone_l * pan_l + sub_mix * sub) * env
    right = (noise_mix * noise_r * (0.2 + 0.8 * q) + tone_mix * tone_r * pan_r + sub_mix * sub) * env

    stereo = np.stack([left, right], axis=1).astype(np.float32)
    stereo = (np.tanh(stereo * drive) / math.tanh(drive)).astype(np.float32)
    peak = float(np.abs(stereo).max()) + 1e-9
    stereo = (stereo / peak) * 0.85
    return _edge_fade(stereo, fade_in_s=min(0.02, duration_s * 0.08), fade_out_s=min(0.005, duration_s * 0.03), sr=sr)


def synth_bass_impact(
    duration_s: float = 0.65,
    sr: int = DEFAULT_SR,
    punch: float = 1.0,
    rng=None,
) -> np.ndarray:
    """Synthesize a tight 808 sub-drop + punchy transient for drops and slam cuts.

    Mono-compatible sub foundation with controlled harmonics so the impact hits
    hard on both subwoofers and phone speakers.
    """
    duration_s = float(duration_s)
    if not math.isfinite(duration_s) or duration_s <= 0.0 or sr <= 0:
        raise ValueError("duration_s and sr must be positive finite numbers")
    n = max(1, int(round(duration_s * sr)))
    if n < 16:
        return np.zeros((n, 2), dtype=np.float32)

    gen = _make_rng(rng, default_seed=202)
    p = float(np.clip(punch, 0.1, 2.0))
    t = np.arange(n, dtype=np.float64) / sr

    # 808 pitch envelope: fast slam from ~155 Hz -> 46 Hz, then slow settle -> 35 Hz
    f_sub = 35.0 + 13.0 * np.exp(-t * 3.8) + (95.0 + 35.0 * min(p, 1.5)) * np.exp(-t * 34.0)
    phase = 2.0 * math.pi * np.cumsum(f_sub) / sr
    decay_rate = max(1.8, 3.6 / max(0.35, duration_s))
    sub_env = np.exp(-t * decay_rate)
    # Slight 2nd-harmonic warmth so phones hear the weight
    sub_body = (np.sin(phase) + 0.16 * p * np.sin(2.0 * phase) * np.exp(-t * 8.0)) * sub_env

    # Mid-bass punch thump (~190 -> 85 Hz over 65 ms)
    f_thump = 85.0 + 135.0 * np.exp(-t * 55.0)
    thump = np.sin(2.0 * math.pi * np.cumsum(f_thump) / sr) * np.exp(-t * 24.0) * (0.48 * p)

    # Stereo high-mid transient snap (short bandpass noise burst for cut clarity)
    nyq = 0.5 * sr
    snap_env = np.exp(-t * 75.0) * (0.28 * p)
    raw_l = gen.standard_normal(n) * snap_env
    raw_r = gen.standard_normal(n) * snap_env
    lo_n = min(0.85, 650.0 / nyq)
    hi_n = min(0.95, 5800.0 / nyq)
    if lo_n < hi_n:
        sos = butter(2, [lo_n, hi_n], btype="band", output="sos")
        snap_l = sosfilt(sos, raw_l)
        snap_r = sosfilt(sos, raw_r)
    else:
        snap_l, snap_r = raw_l, raw_r

    # Combine mono sub + punch with slightly wide upper transient
    mono_core = sub_body + thump
    left = mono_core + snap_l
    right = mono_core + snap_r

    # Warm analog-style saturation
    drive = 1.35 + 0.55 * min(p, 1.5)
    stereo = np.stack([left, right], axis=1).astype(np.float32)
    stereo = (np.tanh(stereo * drive) / math.tanh(drive)).astype(np.float32)

    peak = float(np.abs(stereo).max()) + 1e-9
    stereo = (stereo / peak) * min(0.94, 0.78 + 0.12 * min(p, 1.3))
    return _edge_fade(stereo, fade_in_s=0.0018, fade_out_s=min(0.025, duration_s * 0.12), sr=sr)


def synth_whip_whoosh(
    duration_s: float = 0.22,
    sr: int = DEFAULT_SR,
    pan: float = 0.0,
    rng=None,
) -> np.ndarray:
    """Synthesize a stereo-panned bandpass whip-pan whoosh for directional transitions.

    ``pan`` in ``[-1.0, 1.0]`` controls directional stereo placement (negative = left,
    positive = right, ``0.0`` = balanced stereo sweep across center).
    """
    duration_s = float(duration_s)
    if not math.isfinite(duration_s) or duration_s <= 0.0 or sr <= 0:
        raise ValueError("duration_s and sr must be positive finite numbers")
    n = max(1, int(round(duration_s * sr)))
    if n < 16:
        return np.zeros((n, 2), dtype=np.float32)

    gen = _make_rng(rng, default_seed=303)
    q = np.linspace(0.0, 1.0, n, dtype=np.float64)

    # Skewed bell envelope peaking around 58% so the whip snaps across the cut
    peak_pos = 0.58
    rise = np.clip(q / peak_pos, 0.0, 1.0)
    fall = np.clip((1.0 - q) / (1.0 - peak_pos), 0.0, 1.0)
    env = np.where(q <= peak_pos, np.sin(0.5 * math.pi * rise) ** 1.8, np.sin(0.5 * math.pi * fall) ** 2.2)

    # Sweeping bandpass center frequency: rises sharply into peak, drops smoothly out
    fc_curve = 320.0 + 3600.0 * (env ** 1.3)
    noise_a = _multiband_sweep_bp(gen.standard_normal(n), fc_curve, sr, f_min=260.0, f_max=7800.0, n_bands=7, q_oct=0.9)
    # Subtle low-mid air body for weight
    nyq = 0.5 * sr
    air_sos = butter(2, [min(0.4, 140.0 / nyq), min(0.85, 900.0 / nyq)], btype="band", output="sos")
    air = sosfilt(air_sos, gen.standard_normal(n))
    air /= float(np.sqrt(np.mean(air * air)) + 1e-9)

    mono_core = (0.78 * noise_a + 0.22 * air) * env

    # Stereo panning trajectory:
    # pan == 0 -> balanced stereo sweep (-0.48 -> +0.48)
    # pan != 0 -> directional sweep anchored around pan so side weighting is unmistakable
    pan_val = float(np.clip(pan, -1.0, 1.0))
    if abs(pan_val) < 1e-4:
        pan_curve = np.linspace(-0.48, 0.48, n, dtype=np.float64)
    else:
        sweep_span = 0.28 * (1.0 - 0.55 * abs(pan_val))
        direction = 1.0 if pan_val > 0.0 else -1.0
        pan_curve = np.clip(pan_val + direction * sweep_span * (2.0 * q - 1.0), -1.0, 1.0)

    g_l, g_r = _constant_power_pan(pan_curve)
    stereo = np.stack([mono_core * g_l, mono_core * g_r], axis=1).astype(np.float32)

    peak = float(np.abs(stereo).max()) + 1e-9
    stereo = (stereo / peak) * 0.80
    return _edge_fade(stereo, fade_in_s=min(0.006, duration_s * 0.08), fade_out_s=min(0.012, duration_s * 0.12), sr=sr)


def synth_hit(
    duration_s: float = 0.18,
    sr: int = DEFAULT_SR,
    brightness: float = 0.5,
    rng=None,
) -> np.ndarray:
    """Synthesize a crisp percussive cut accent.

    ``brightness`` in ``[0.0, 1.0]`` shifts spectral balance from warm low-mid thud
    (0.0) to crisp, snappy transient click (1.0).
    """
    duration_s = float(duration_s)
    if not math.isfinite(duration_s) or duration_s <= 0.0 or sr <= 0:
        raise ValueError("duration_s and sr must be positive finite numbers")
    n = max(1, int(round(duration_s * sr)))
    if n < 16:
        return np.zeros((n, 2), dtype=np.float32)

    gen = _make_rng(rng, default_seed=404)
    br = float(np.clip(brightness, 0.0, 1.0))
    t = np.arange(n, dtype=np.float64) / sr

    # Tight tonal punch body
    f0 = 72.0 + 48.0 * br
    f_body = f0 + (140.0 + 180.0 * br) * np.exp(-t * 48.0)
    body = np.sin(2.0 * math.pi * np.cumsum(f_body) / sr) * np.exp(-t * (18.0 + 10.0 * br))

    # Crisp filtered percussive click/snap
    nyq = 0.5 * sr
    click_lo = (700.0 + 1800.0 * br) / nyq
    click_hi = min(0.95, (3200.0 + 7500.0 * br) / nyq)
    noise_l = gen.standard_normal(n)
    noise_r = gen.standard_normal(n)
    if click_lo < click_hi:
        sos = butter(2, [min(click_lo, click_hi * 0.7), click_hi], btype="band", output="sos")
        snap_l = sosfilt(sos, noise_l)
        snap_r = sosfilt(sos, noise_r)
    else:
        snap_l, snap_r = noise_l, noise_r
    snap_env = np.exp(-t * (55.0 + 35.0 * (1.0 - br)))
    snap_l *= snap_env / (float(np.abs(snap_l).max()) + 1e-9)
    snap_r *= snap_env / (float(np.abs(snap_r).max()) + 1e-9)

    body_w = 0.88 - 0.42 * br
    snap_w = 0.22 + 0.68 * br
    left = body_w * body + snap_w * snap_l
    right = body_w * body + snap_w * snap_r

    stereo = np.stack([left, right], axis=1).astype(np.float32)
    stereo = (np.tanh(stereo * 1.45) / math.tanh(1.45)).astype(np.float32)
    peak = float(np.abs(stereo).max()) + 1e-9
    stereo = (stereo / peak) * 0.82
    return _edge_fade(stereo, fade_in_s=0.001, fade_out_s=min(0.015, duration_s * 0.15), sr=sr)


# -----------------------------------------------------------------------------
# Intelligent Sound Design Placement
# -----------------------------------------------------------------------------

def _mix_into(buf: np.ndarray, fx: np.ndarray, start_sample: int, gain: float = 1.0) -> None:
    if gain <= 0.0 or len(fx) == 0 or len(buf) == 0:
        return
    a0 = max(0, int(start_sample))
    src0 = a0 - int(start_sample)
    if src0 >= len(fx) or a0 >= len(buf):
        return
    count = min(len(fx) - src0, len(buf) - a0)
    if count > 0:
        buf[a0:a0 + count] += fx[src0:src0 + count] * np.float32(gain)


def _direction_to_pan(direction: str | None, fallback_idx: int) -> float:
    d = (direction or "").strip().lower()
    if any(k in d for k in ("left", "west", "ccw")):
        return -0.68
    if any(k in d for k in ("right", "east", "cw")):
        return 0.68
    if any(k in d for k in ("zoom", "push", "pull", "center", "in", "out", "up", "down")):
        return 0.0
    return -0.45 if (fallback_idx % 2 == 0) else 0.45


def design_sfx_track(
    plan: Sequence[dict] | None,
    total_s: float,
    *,
    sr: int = DEFAULT_SR,
    style: str = "cinematic",
    drop_t: float | None = None,
    breaks: Iterable[tuple[float, float]] = (),
    speech_windows: Iterable[tuple[float, float]] = (),
    no_sfx: bool = False,
    original: bool = False,
    has_music: bool = True,
    intensity: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Build a taste-driven, speech-aware stereo SFX layer for an edit timeline.

    Places risers before drops, tight sub-impacts on drops/climax hits, stereo
    whip-whooshes on directional/zoom transitions, and crisp cut hits on accents.
    Strictly returns silence when ``no_sfx=True`` or ``original=True``.
    """
    total_s = float(total_s)
    if not math.isfinite(total_s) or total_s <= 0.0 or sr <= 0:
        return np.zeros((0, 2), dtype=np.float32)

    n_total = int(round(total_s * sr))
    out = np.zeros((n_total, 2), dtype=np.float32)
    if no_sfx or original or intensity <= 0.0:
        return out

    shots = list(plan or ())
    st = _normalize_sfx_style(style)
    gen = _make_rng(seed, default_seed=777)
    scale = float(np.clip(intensity, 0.0, 1.5)) * (0.78 if has_music else 1.0)
    break_list = [(float(a), float(b)) for a, b in (breaks or ()) if float(b) > float(a)]

    # Gather speech/dialogue windows from explicit argument + dialogue shots
    sp_wins: list[tuple[float, float]] = []
    for a, b in (speech_windows or ()):
        if float(b) > float(a):
            sp_wins.append((float(a), float(b)))
    for p in shots:
        if p.get("dialogue"):
            t0 = float(p.get("t0", 0.0))
            dur = float(p.get("dur", 0.0))
            if dur > 0.0:
                sp_wins.append((t0, t0 + dur))

    # Locate primary drop time
    resolved_drop = float(drop_t) if drop_t is not None and math.isfinite(float(drop_t)) else None
    if resolved_drop is None:
        for p in shots:
            if p.get("is_drop") or str(p.get("phase", "")).lower() == "drop":
                resolved_drop = float(p.get("t0", 0.0))
                break

    # 1. Riser leading into the drop + primary bass impact on the drop
    impact_times: list[float] = []
    if resolved_drop is not None and 0.4 <= resolved_drop < total_s - 0.05:
        gap0 = next((a for a, b in break_list if abs(b - resolved_drop) < 0.08), resolved_drop)
        riser_max = 2.2 if st in ("hard_phonk", "dark_aura", "velocity_flow") else 1.7
        riser_dur = min(riser_max, max(0.0, gap0 - 0.08))
        if riser_dur >= 0.45:
            riser_fx = synth_riser(riser_dur, sr=sr, style=st, rng=gen)
            riser_gain = (0.30 if st != "cinematic" else 0.22) * scale
            _mix_into(out, riser_fx, int(round((gap0 - riser_dur) * sr)), gain=riser_gain)

        punch = 1.25 if st == "hard_phonk" else (1.1 if st in ("dark_aura", "velocity_flow") else 0.85)
        impact_dur = 0.72 if st in ("dark_aura", "cinematic") else 0.62
        impact_fx = synth_bass_impact(impact_dur, sr=sr, punch=punch, rng=gen)
        impact_gain = (0.46 if st != "cinematic" else 0.34) * scale
        _mix_into(out, impact_fx, int(round(resolved_drop * sr)), gain=impact_gain)
        impact_times.append(resolved_drop)

    # 2. Per-shot transition whooshes, climax impacts, and percussive accents
    last_whoosh_t = -10.0
    last_hit_t = -10.0
    whoosh_idx = 0
    whoosh_tokens = ("whip", "pan", "zoom", "slide", "swish", "spin", "whoosh", "wipe")

    for idx, p in enumerate(shots):
        t0 = float(p.get("t0", 0.0))
        if not (0.0 <= t0 < total_s):
            continue
        shot_dur = float(p.get("dur", 0.5))
        phase = str(p.get("phase", "")).lower()
        tin = str(p.get("tin") or p.get("transition_in") or "").lower()
        tdir = str(p.get("transition_dir") or p.get("dir") or "")
        explicit_sfx = str(p.get("sfx") or "").lower()
        impact_str = float(p.get("impact_strength", 0.0) or 0.0)

        # Climax or explicit impact cut (spaced away from primary drop)
        wants_impact = (
            explicit_sfx in ("impact", "sub", "drop", "bass_impact")
            or (phase == "climax" and idx > 0)
            or (impact_str >= 0.88 and idx > 0)
        )
        if wants_impact and all(abs(t0 - it) >= 1.4 for it in impact_times):
            fx = synth_bass_impact(0.55, sr=sr, punch=0.95 if st != "cinematic" else 0.75, rng=gen)
            _mix_into(out, fx, int(round(t0 * sr)), gain=0.34 * scale)
            impact_times.append(t0)

        # Directional whip / zoom transition whoosh
        wants_whoosh = (
            explicit_sfx in ("whoosh", "whip", "whip_whoosh")
            or any(tok in tin for tok in whoosh_tokens)
        )
        if wants_whoosh and t0 >= 0.08 and (t0 - last_whoosh_t) >= 0.22:
            pan = _direction_to_pan(tdir or tin, whoosh_idx)
            whoosh_idx += 1
            wdur = float(np.clip(min(0.24, shot_dur * 0.65), 0.14, 0.26))
            fx = synth_whip_whoosh(wdur, sr=sr, pan=pan, rng=gen)
            # Align whoosh peak (~58%) onto the cut timestamp
            start_s = t0 - 0.58 * wdur
            _mix_into(out, fx, int(round(start_s * sr)), gain=0.26 * scale)
            last_whoosh_t = t0

        # Crisp percussive cut accent (respect spacing so rapid cascades don't muddy)
        wants_hit = (
            explicit_sfx == "hit"
            or (impact_str >= 0.62 and not wants_whoosh and all(abs(t0 - it) >= 0.25 for it in impact_times))
        )
        if wants_hit and (t0 - last_hit_t) >= 0.18:
            br = 0.72 if st in ("hard_phonk", "velocity_flow") else (0.38 if st == "dark_aura" else 0.45)
            fx = synth_hit(0.16, sr=sr, brightness=br, rng=gen)
            # Reduce slightly on rapid micro-cuts to prevent buildup
            rapid_trim = 0.72 if shot_dur < 0.28 else 1.0
            _mix_into(out, fx, int(round(t0 * sr)), gain=0.26 * scale * rapid_trim)
            last_hit_t = t0

    # 3. Smoothly duck SFX around dialogue/speech windows so voice stays crystal clear
    if sp_wins:
        env = compute_ducking_envelope(sp_wins, n_total, sr=sr, duck_db=-12.0, attack_ms=25.0, release_ms=220.0)
        out *= env[:, None]

    # Gentle safety peak ceiling on SFX bus
    peak = float(np.abs(out).max())
    if peak > 0.90:
        out *= np.float32(0.90 / peak)
    return out


# -----------------------------------------------------------------------------
# ITU-R BS.1770-4 Loudness, Dialogue Ducking & Broadcast Mastering
# -----------------------------------------------------------------------------

def _k_weighting_filters(sr: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return ITU-R BS.1770-4 Stage-1 (high-shelf) and Stage-2 (RLB high-pass) IIR coefficients."""
    if sr == 48000:
        b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64)
        a1 = np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64)
        b2 = np.array([1.0, -2.0, 1.0], dtype=np.float64)
        a2 = np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64)
        return (b1, a1), (b2, a2)

    # Analog prototypes per ITU-R BS.1770-4 / pyloudnorm specification, discretized via bilinear transform
    f0 = 1681.9744509555319
    g_db = 3.99984385397
    q = 0.7071752369554193
    k = math.tan(math.pi * f0 / sr)
    vh = 10.0 ** (g_db / 20.0)
    vb = vh ** 0.499666774155
    a0 = 1.0 + k / q + k * k
    b1 = np.array([(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
    a1 = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])

    # Stage 2: 38.13547 Hz RLB high-pass
    w0 = 2.0 * math.pi * 38.13547087602444
    q2 = 0.5003270373238773
    b2, a2 = bilinear([1.0, 0.0, 0.0], [1.0, w0 / q2, w0 * w0], fs=sr)
    return (b1, a1), (b2, a2)


def measure_lufs(audio: np.ndarray, sr: int = DEFAULT_SR) -> float:
    """Measure integrated stereo loudness in LUFS per ITU-R BS.1770-4.

    Returns ``-inf`` for silent or empty buffers.
    """
    from scipy.signal import lfilter

    x = _as_stereo_f32(audio).astype(np.float64)
    n = len(x)
    if n == 0 or float(np.abs(x).max()) < 1e-8:
        return -float("inf")

    (b1, a1), (b2, a2) = _k_weighting_filters(int(sr))
    y = lfilter(b1, a1, x, axis=0)
    y = lfilter(b2, a2, y, axis=0)
    power = np.sum(y * y, axis=1)  # Stereo L + R channel weights are both 1.0

    block = int(round(0.4 * sr))
    hop = max(1, int(round(0.1 * sr)))
    if n < block:
        mean_p = float(np.mean(power))
        return -float("inf") if mean_p <= 1e-16 else float(-0.691 + 10.0 * math.log10(mean_p))

    csum = np.concatenate(([0.0], np.cumsum(power)))
    starts = np.arange(0, n - block + 1, hop)
    z = (csum[starts + block] - csum[starts]) / float(block)
    z = np.maximum(z, 1e-20)
    loud = -0.691 + 10.0 * np.log10(z)

    # Absolute gate (-70 LUFS)
    abs_mask = loud > -70.0
    if not np.any(abs_mask):
        return -float("inf")
    mean_abs = float(np.mean(z[abs_mask]))
    rel_gate = -0.691 + 10.0 * math.log10(max(mean_abs, 1e-20)) - 10.0

    # Relative gate (-10 LU below absolute-gated mean)
    rel_mask = abs_mask & (loud > rel_gate)
    if not np.any(rel_mask):
        return float(-0.691 + 10.0 * math.log10(max(mean_abs, 1e-20)))
    mean_rel = float(np.mean(z[rel_mask]))
    return float(-0.691 + 10.0 * math.log10(max(mean_rel, 1e-20)))


def measure_true_peak_db(audio: np.ndarray, oversample: int = 4) -> float:
    """Measure inter-sample true peak in dBFS using polyphase oversampling."""
    x = _as_stereo_f32(audio)
    if len(x) == 0:
        return -float("inf")
    raw_peak = float(np.abs(x).max())
    if raw_peak < 1e-9:
        return -float("inf")
    if oversample > 1 and len(x) >= 16:
        up = resample_poly(x.astype(np.float64), oversample, 1, axis=0)
        peak = max(raw_peak, float(np.abs(up).max()))
    else:
        peak = raw_peak
    return float(20.0 * math.log10(max(peak, 1e-12)))


def compute_ducking_envelope(
    speech_source,
    n_samples: int,
    sr: int = DEFAULT_SR,
    *,
    duck_db: float = -8.0,
    attack_ms: float = 35.0,
    release_ms: float = 280.0,
    hold_ms: float = 60.0,
    threshold: float = 0.025,
) -> np.ndarray:
    """Compute a smooth sidechain gain envelope in ``[10**(duck_db/20), 1.0]``.

    ``speech_source`` may be either a 1D/2D foreground voice PCM array OR an
    iterable of ``(start_s, end_s)`` dialogue time intervals.
    """
    n_samples = int(n_samples)
    if n_samples <= 0:
        return np.ones(0, dtype=np.float32)

    duck_lin = float(10.0 ** (min(0.0, float(duck_db)) / 20.0))
    if speech_source is None or duck_lin >= 0.9999:
        return np.ones(n_samples, dtype=np.float32)

    hop = max(1, int(round(0.01 * sr)))  # 10 ms control frame rate
    n_frames = max(1, int(math.ceil(n_samples / hop)))

    if isinstance(speech_source, np.ndarray):
        v = _as_stereo_f32(speech_source)
        mono = np.mean(np.abs(v), axis=1)
        if len(mono) < n_samples:
            mono = np.pad(mono, (0, n_samples - len(mono)))
        else:
            mono = mono[:n_samples]
        pad_rem = n_frames * hop - len(mono)
        if pad_rem > 0:
            mono = np.pad(mono, (0, pad_rem))
        rms = np.sqrt(np.mean(mono.reshape(n_frames, hop) ** 2, axis=1))
        activity = np.clip((rms - 0.25 * threshold) / max(1e-6, 0.75 * threshold), 0.0, 1.0)
    else:
        activity = np.zeros(n_frames, dtype=np.float64)
        for item in speech_source:
            a_s, b_s = float(item[0]), float(item[1])
            if b_s <= a_s:
                continue
            i0 = max(0, int(math.floor(a_s * sr / hop)))
            i1 = min(n_frames, int(math.ceil(b_s * sr / hop)))
            if i1 > i0:
                activity[i0:i1] = 1.0

    if not np.any(activity > 1e-4):
        return np.ones(n_samples, dtype=np.float32)

    # Hold extends speech presence slightly so rapid gaps between words don't pump
    hold_frames = max(1, int(round(hold_ms / 10.0)))
    if hold_frames > 1:
        activity = maximum_filter1d(activity, size=hold_frames, mode="constant", cval=0.0)

    # Smooth exponential attack / release at 100 Hz control rate
    a_up = 1.0 - math.exp(-10.0 / max(5.0, float(attack_ms)))
    a_dn = 1.0 - math.exp(-10.0 / max(20.0, float(release_ms)))
    sm = np.empty(n_frames, dtype=np.float64)
    cur = 0.0
    for i, lvl in enumerate(activity):
        cur += (lvl - cur) * (a_up if lvl > cur else a_dn)
        sm[i] = cur

    # Slight lookahead (~20 ms) so music dips right as speech starts
    la = max(0, int(round(20.0 / 10.0)))
    if la > 0 and n_frames > la:
        sm = np.concatenate([sm[la:], np.full(la, sm[-1])])

    frame_centers = np.arange(n_frames, dtype=np.float64) * hop + 0.5 * hop
    sample_act = np.interp(np.arange(n_samples, dtype=np.float64), frame_centers, sm)
    env = 1.0 - (1.0 - duck_lin) * np.clip(sample_act, 0.0, 1.0)
    return env.astype(np.float32)


def _soft_knee_true_peak_limit(
    x: np.ndarray,
    sr: int,
    true_peak_db: float = -1.0,
    knee_db: float = 2.0,
) -> np.ndarray:
    """Zero-delay lookahead soft-knee true-peak limiter guaranteed <= true_peak_db."""
    n = len(x)
    if n == 0:
        return x.astype(np.float32)
    ceil_lin = float(10.0 ** (float(true_peak_db) / 20.0))
    if float(np.abs(x).max()) < ceil_lin * (10.0 ** (-knee_db / 20.0)):
        return x.astype(np.float32)

    y = x.astype(np.float64)
    # 4x oversampled stereo-linked instantaneous true peak per sample
    if n >= 16:
        up = resample_poly(y, 4, 1, axis=0)
        up = up[: 4 * n].reshape(n, 4, 2)
        tp_sample = np.max(np.abs(up), axis=(1, 2))
    else:
        tp_sample = np.max(np.abs(y), axis=1)

    # Zero-delay centered lookahead peak envelope (~5 ms window)
    look = max(3, int(round(0.005 * sr)))
    if look % 2 == 0:
        look += 1
    env = maximum_filter1d(tp_sample, size=look, mode="nearest")
    env_db = 20.0 * np.log10(np.maximum(env, 1e-12))

    # C^1 smooth soft-knee transfer curve with strict ceiling <= true_peak_db
    w = max(0.25, float(knee_db))
    t_db = float(true_peak_db)
    over = env_db - (t_db - w)
    gain_db = np.where(
        over <= 0.0,
        0.0,
        np.where(
            over < 2.0 * w,
            -(over * over) / (4.0 * w),
            t_db - env_db,
        ),
    )

    # Smooth gain curve in dB in O(N) time (cascaded box filters approximate Gaussian)
    # while strictly preserving peak attenuation so transients never overshoot.
    att_w = max(3, int(round(0.003 * sr)))
    smooth_gain_db = uniform_filter1d(uniform_filter1d(gain_db, size=att_w, mode="nearest"), size=att_w, mode="nearest")
    final_gain_db = np.minimum(smooth_gain_db, gain_db + 0.05)
    rel_w = max(5, int(round(0.025 * sr)))
    rel_db = uniform_filter1d(uniform_filter1d(final_gain_db, size=rel_w, mode="nearest"), size=rel_w, mode="nearest")
    applied_db = np.minimum(final_gain_db, 0.45 * rel_db + 0.55 * final_gain_db)
    gain_lin = 10.0 ** (applied_db / 20.0)
    limited = y * gain_lin[:, None]

    # Soft-clip safety net strictly below ceil_lin
    soft_thresh = ceil_lin * 0.985
    mag = np.abs(limited)
    headroom = ceil_lin - soft_thresh
    excess = np.maximum(0.0, mag - soft_thresh)
    limited = np.where(
        mag > soft_thresh,
        np.sign(limited) * (soft_thresh + headroom * np.tanh(excess / max(headroom, 1e-9))),
        limited,
    )

    # Final 4x true-peak verification trim so inter-sample peaks strictly respect true_peak_db
    if n >= 16:
        tp_after = float(np.abs(resample_poly(limited, 4, 1, axis=0)).max())
    else:
        tp_after = float(np.abs(limited).max())
    if tp_after > ceil_lin:
        limited *= (ceil_lin * 0.998) / tp_after

    return limited.astype(np.float32)


def master_audio(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    *,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.0,
    highpass_hz: float = 30.0,
    voice: np.ndarray | None = None,
    speech_windows: Iterable[tuple[float, float]] | None = None,
    duck_db: float = -8.0,
    sfx: np.ndarray | None = None,
    preserve_silence: bool = True,
) -> np.ndarray:
    """Master stereo audio for TikTok / IG Reels / YouTube Shorts playback.

    Pipeline:
    1. Optional smooth dialogue ducking (around ``voice`` PCM or ``speech_windows``)
       and optional ``sfx`` bus summation.
    2. Zero-phase 30 Hz high-pass filter for tight low-end translation.
    3. ITU-R BS.1770-4 integrated loudness normalization targeting ``-14.0 LUFS``.
    4. Zero-delay soft-knee 4x oversampled true-peak limiting at ``-1.0 dBFS``.

    Guarantees finite ``float32`` stereo output with zero digital clipping and
    zero sample delay (preserving waveform verification alignment).
    """
    bed = _as_stereo_f32(audio).copy()
    n = len(bed)
    if n == 0:
        return bed

    sfx_buf = None
    if sfx is not None:
        s_arr = _as_stereo_f32(sfx)
        if len(s_arr) < n:
            s_arr = np.pad(s_arr, ((0, n - len(s_arr)), (0, 0)))
        sfx_buf = s_arr[:n].copy()

    voice_buf = None
    if voice is not None:
        v_arr = _as_stereo_f32(voice)
        if len(v_arr) < n:
            v_arr = np.pad(v_arr, ((0, n - len(v_arr)), (0, 0)))
        voice_buf = v_arr[:n].copy()

    # 1. Dialogue ducking
    duck_env = None
    if voice_buf is not None:
        duck_env = compute_ducking_envelope(voice_buf, n, sr=sr, duck_db=duck_db)
    elif speech_windows is not None:
        duck_env = compute_ducking_envelope(speech_windows, n, sr=sr, duck_db=duck_db)

    if duck_env is not None:
        bed *= duck_env[:, None]
        if sfx_buf is not None:
            sfx_buf *= duck_env[:, None]

    mix = bed
    if sfx_buf is not None:
        mix = mix + sfx_buf
    if voice_buf is not None:
        mix = mix + voice_buf

    # Preserve genuine silence (never amplify digital zero / intentional silence)
    if preserve_silence and float(np.abs(mix).max()) < 1e-6:
        return np.zeros((n, 2), dtype=np.float32)

    # 2. Zero-phase high-pass filter for subsonic rumble cleanup & phone-speaker tightness
    if highpass_hz and highpass_hz > 0.0 and n >= 32 and highpass_hz < 0.45 * sr:
        sos_hp = butter(2, float(highpass_hz) / (0.5 * sr), btype="high", output="sos")
        mix = sosfiltfilt(sos_hp, mix.astype(np.float64), axis=0).astype(np.float32)

    # 3 & 4. Iterative loudness normalization + soft-knee true-peak limiting (2 passes)
    out = mix.astype(np.float64)
    for _ in range(2):
        cur_lufs = measure_lufs(out, sr=sr)
        if not math.isfinite(cur_lufs):
            break
        gain_db = float(np.clip(float(target_lufs) - cur_lufs, -24.0, 24.0))
        if abs(gain_db) > 0.05:
            out = out * (10.0 ** (gain_db / 20.0))
        out = _soft_knee_true_peak_limit(out, sr=sr, true_peak_db=true_peak_db).astype(np.float64)

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    ceil_lin = float(10.0 ** (float(true_peak_db) / 20.0))
    peak = float(np.abs(out).max())
    if peak > ceil_lin:
        out *= np.float32((ceil_lin * 0.998) / peak)
    return np.ascontiguousarray(out, dtype=np.float32)
