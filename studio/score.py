"""Existing-recording provenance, waveform verification, and procedural starter tracks."""
import hashlib
import math
import numpy as np
from scipy.signal import butter, sosfilt

from . import sound_design


def verify(reference, decoded, sr=48000, exact=False):
    """Normalized waveform match across distributed windows, including encoder/limiter delay."""
    from scipy.signal import correlate
    if reference is None:
        return {'verified':False,'matches':[]}
    n = min(len(reference),len(decoded))
    width = sr//2
    if n < 3*width:
        return {'verified':False,'matches':[]}
    matches, delays = [], []
    for a in np.linspace(0,n-width-sr//10,7,dtype=int):
        x = reference[a:a+width].mean(1).astype(float)
        left = max(0,a-sr//10)
        y = decoded[left:a+width+sr//10].mean(1).astype(float)
        x -= x.mean()
        energy = np.r_[0,np.cumsum(y*y)]
        norm = np.linalg.norm(x)*np.sqrt(np.maximum(0,energy[width:]-energy[:-width]))
        corr = correlate(y,x,mode='valid',method='fft')/(norm+1e-8)
        k = int(np.argmax(corr))
        matches.append(round(float(corr[k]),3))
        delays.append(int(k+left-a))
    valid = [k for k,m in zip(delays,matches) if m>.30]
    ok = len(valid)>=4 and sum(abs(k-np.median(valid))<=48 for k in valid)>=4
    if exact:
        ok = ok and sum(abs(k)<=sr//1000 for k in valid)>=4
    return dict(verified=bool(ok),matches=matches,delay_samples=delays)


def excerpt(music, total, sound):
    if music is None:
        return None, {}
    a = round(music['start']*48000)
    audio = np.asarray(music['audio'][a:a+round(total*48000)])
    # The reference outlives the source analysis during candidate competition.
    # A short NumPy view would otherwise keep the entire decoded recording
    # alive. Own only the exact selected samples, not their backing buffer.
    if not audio.flags.owndata or not audio.flags.c_contiguous:
        audio=audio.copy(order="C")
    return audio, dict(title=(sound or {}).get('title'),source=(sound or {}).get('source'),
                       selection={k:sound[k] for k in ('artist','license','filename','id','target','auditions','trend_matches','section_reason','fit_confidence') if sound and k in sound},
                       start_sample=a,samples=len(audio),sha256=hashlib.sha256(audio.reshape(-1).view(np.uint8)).hexdigest())


# -----------------------------------------------------------------------------
# Punchy, Beat-Accurate Procedural Starter Track Engine
# -----------------------------------------------------------------------------

STARTER_STYLES = (
    "hard_phonk",
    "dark_aura",
    "velocity_flow",
    "cinematic_emotional",
)

_STARTER_STYLE_ALIASES = {
    "hard_phonk": "hard_phonk",
    "phonk": "hard_phonk",
    "hard": "hard_phonk",
    "sports": "hard_phonk",
    "sports_hype": "hard_phonk",
    "football": "hard_phonk",
    "combat": "hard_phonk",
    "boxing": "hard_phonk",
    "mma": "hard_phonk",
    "gym": "hard_phonk",
    "drift": "hard_phonk",
    "aggressive": "hard_phonk",
    "drill": "hard_phonk",
    "dark_aura": "dark_aura",
    "aura": "dark_aura",
    "dark": "dark_aura",
    "moody": "dark_aura",
    "automotive_ramp": "dark_aura",
    "automotive": "dark_aura",
    "car": "dark_aura",
    "cars": "dark_aura",
    "synthwave": "dark_aura",
    "techno": "dark_aura",
    "velocity_flow": "velocity_flow",
    "velocity": "velocity_flow",
    "flow": "velocity_flow",
    "trap": "velocity_flow",
    "electronic": "velocity_flow",
    "hip_hop": "velocity_flow",
    "hip hop": "velocity_flow",
    "rap": "velocity_flow",
    "hype": "velocity_flow",
    "kinetic_minimal": "velocity_flow",
    "minimal": "velocity_flow",
    "energetic": "velocity_flow",
    "cinematic_emotional": "cinematic_emotional",
    "cinematic": "cinematic_emotional",
    "emotional": "cinematic_emotional",
    "sad": "cinematic_emotional",
    "tribute": "cinematic_emotional",
    "calm": "cinematic_emotional",
    "slow": "cinematic_emotional",
    "smooth": "cinematic_emotional",
    "piano": "cinematic_emotional",
    "ambient": "cinematic_emotional",
    "orchestral": "cinematic_emotional",
    "luxury": "cinematic_emotional",
}

_STYLE_DEFAULTS = {
    "hard_phonk": dict(bpm_range=(126, 140), default_bpm=132.0, mood="aggressive"),
    "dark_aura": dict(bpm_range=(108, 122), default_bpm=116.0, mood="dark"),
    "velocity_flow": dict(bpm_range=(130, 146), default_bpm=138.0, mood="hype"),
    "cinematic_emotional": dict(bpm_range=(82, 96), default_bpm=88.0, mood="emotional"),
}


def normalize_starter_style(style_name) -> str:
    """Normalize any edit style/genre string into a canonical procedural starter style."""
    key = str(style_name or "velocity_flow").strip().lower().replace("-", "_")
    if key in _STARTER_STYLE_ALIASES:
        return _STARTER_STYLE_ALIASES[key]
    key_sp = key.replace("_", " ")
    if key_sp in _STARTER_STYLE_ALIASES:
        return _STARTER_STYLE_ALIASES[key_sp]
    for token, canon in _STARTER_STYLE_ALIASES.items():
        if token in key or token in key_sp:
            return canon
    return "velocity_flow"


def _midi_hz(note: float) -> float:
    return 440.0 * (2.0 ** ((float(note) - 69.0) / 12.0))


def _place(buf: np.ndarray, sample: np.ndarray, pos: int, gain: float = 1.0) -> None:
    if gain <= 0.0 or pos >= len(buf) or len(sample) == 0:
        return
    a0 = max(0, int(pos))
    s0 = a0 - int(pos)
    count = min(len(sample) - s0, len(buf) - a0)
    if count <= 0:
        return
    if sample.ndim == 1:
        buf[a0:a0 + count] += (sample[s0:s0 + count] * np.float32(gain))[:, None]
    else:
        buf[a0:a0 + count] += sample[s0:s0 + count] * np.float32(gain)


def _drum_kick(sr: int, punch: float = 1.0, dur_s: float = 0.24) -> np.ndarray:
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    f = 46.0 + (115.0 + 35.0 * punch) * np.exp(-t * 44.0)
    body = np.sin(2.0 * math.pi * np.cumsum(f) / sr) * np.exp(-t * 13.5)
    click = np.sin(2.0 * math.pi * 1650.0 * t) * np.exp(-t * 210.0) * (0.28 * punch)
    x = np.tanh((body + click) * (1.5 + 0.4 * punch)) / math.tanh(1.5 + 0.4 * punch)
    fi = max(1, int(0.0012 * sr))
    x[:fi] *= np.linspace(0.0, 1.0, fi)
    return np.stack([x, x], axis=1).astype(np.float32)


def _drum_snare(sr: int, rng: np.random.Generator, tight: bool = True) -> np.ndarray:
    dur_s = 0.19 if tight else 0.34
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    body = np.sin(2.0 * math.pi * np.cumsum(165.0 + 130.0 * np.exp(-t * 55.0)) / sr) * np.exp(-t * 26.0)
    nyq = 0.5 * sr
    sos = butter(2, [min(0.8, 1200.0 / nyq), min(0.95, 9000.0 / nyq)], btype="band", output="sos")
    nl = sosfilt(sos, rng.standard_normal(n))
    nr = sosfilt(sos, rng.standard_normal(n))
    decay = 24.0 if tight else 12.0
    # Layered clap-like micro-bursts for crisp modern trap/phonk snap
    env = np.exp(-t * decay) + 0.45 * np.exp(-np.maximum(0.0, t - 0.011) * (decay * 1.4)) * (t >= 0.011)
    nl = nl / (float(np.abs(nl).max()) + 1e-9) * env
    nr = nr / (float(np.abs(nr).max()) + 1e-9) * env
    left = np.tanh((0.55 * body + 0.72 * nl) * 1.4) / math.tanh(1.4)
    right = np.tanh((0.55 * body + 0.72 * nr) * 1.4) / math.tanh(1.4)
    return np.stack([left, right], axis=1).astype(np.float32)


def _drum_hat(sr: int, rng: np.random.Generator, open_hat: bool = False) -> np.ndarray:
    dur_s = 0.22 if open_hat else 0.055
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    nyq = 0.5 * sr
    sos = butter(2, min(0.92, 6500.0 / nyq), btype="high", output="sos")
    nl = sosfilt(sos, rng.standard_normal(n))
    nr = sosfilt(sos, rng.standard_normal(n))
    # Metallic FM sheen
    metal = np.sin(2.0 * math.pi * 6200.0 * t + 1.8 * np.sin(2.0 * math.pi * 3920.0 * t)) * 0.22
    env = np.exp(-t * (16.0 if open_hat else 78.0))
    left = (nl / (float(np.abs(nl).max()) + 1e-9) + metal) * env
    right = (nr / (float(np.abs(nr).max()) + 1e-9) - metal) * env
    return np.stack([left, right], axis=1).astype(np.float32) * 0.55


def _synth_808_note(freq_hz: float, dur_s: float, sr: int, drive: float = 2.2, glide_from: float | None = None) -> np.ndarray:
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    if glide_from is not None and glide_from > 0.0:
        f = freq_hz + (glide_from - freq_hz) * np.exp(-t * 28.0)
    else:
        f = freq_hz + freq_hz * 0.9 * np.exp(-t * 48.0)
    phase = 2.0 * math.pi * np.cumsum(f) / sr
    env = np.exp(-t * (2.1 / max(0.3, dur_s)))
    # Controlled 2nd/3rd harmonics via soft saturation so 808s cut through phone speakers
    raw = np.sin(phase) + 0.14 * np.sin(2.0 * phase) * np.exp(-t * 6.0)
    x = (np.tanh(raw * drive) / math.tanh(drive)) * env
    fi = max(1, int(0.002 * sr))
    fo = max(1, min(n // 4, int(0.015 * sr)))
    x[:fi] *= np.linspace(0.0, 1.0, fi)
    x[-fo:] *= np.linspace(1.0, 0.0, fo)
    return np.stack([x, x], axis=1).astype(np.float32)


def _synth_cowbell(freq_hz: float, dur_s: float, sr: int) -> np.ndarray:
    """Classic Memphis/Drift Phonk 808 cowbell voice tuned to ``freq_hz``."""
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    # Classic 808 cowbell ratio ~ 1.0 : 1.481 (540 Hz / 800 Hz)
    osc1 = np.sign(np.sin(2.0 * math.pi * freq_hz * t))
    osc2 = np.sign(np.sin(2.0 * math.pi * (freq_hz * 1.481) * t))
    raw = 0.55 * osc1 + 0.45 * osc2
    nyq = 0.5 * sr
    f_lo = max(120.0, freq_hz * 0.65)
    f_hi = min(nyq * 0.92, freq_hz * 3.8)
    sos = butter(2, [f_lo / nyq, f_hi / nyq], btype="band", output="sos")
    filt = sosfilt(sos, raw)
    env = 0.45 * np.exp(-t * 36.0) + 0.55 * np.exp(-t * 9.5)
    x = np.tanh((filt / (float(np.abs(filt).max()) + 1e-9)) * 2.1) / math.tanh(2.1)
    x = x * env
    fo = max(1, min(n // 4, int(0.008 * sr)))
    x[-fo:] *= np.linspace(1.0, 0.0, fo)
    # Slight stereo widening via micro-delay on right channel
    d = max(1, int(0.0007 * sr))
    right = np.concatenate([np.zeros(d, dtype=np.float64), x[:-d]])
    return np.stack([x, right], axis=1).astype(np.float32)


def _synth_pluck(freq_hz: float, dur_s: float, sr: int, bright: float = 0.7) -> np.ndarray:
    """Crisp stereo electronic/trap synth pluck."""
    n = max(16, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    w = 2.0 * math.pi * freq_hz * t
    # Saw-like bandlimited harmonic stack with fast bright harmonic decay
    env_h = np.exp(-t * (16.0 - 6.0 * bright))
    left = (
        0.52 * np.sin(w * 0.997)
        + 0.28 * np.sin(2.0 * w * 0.998) * env_h
        + 0.14 * np.sin(3.0 * w) * (env_h ** 1.4)
        + 0.08 * np.sin(4.0 * w) * (env_h ** 1.8)
    )
    right = (
        0.52 * np.sin(w * 1.003)
        + 0.28 * np.sin(2.0 * w * 1.002) * env_h
        + 0.14 * np.sin(3.0 * w * 1.001) * (env_h ** 1.4)
        + 0.08 * np.sin(4.0 * w) * (env_h ** 1.8)
    )
    amp = np.exp(-t * (6.5 / max(0.25, dur_s)))
    fi = max(1, int(0.002 * sr))
    amp[:fi] *= np.linspace(0.0, 1.0, fi)
    return np.stack([left * amp, right * amp], axis=1).astype(np.float32)


def _synth_pad_chord(midi_notes, dur_s: float, sr: int, cutoff_hz: float = 1600.0, warm: bool = True) -> np.ndarray:
    """Lush stereo detuned pad / warm electric-piano chord."""
    n = max(32, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    detunes = (-0.006, 0.0, 0.006) if warm else (-0.011, -0.003, 0.004, 0.011)
    for idx, note in enumerate(midi_notes):
        f0 = _midi_hz(note)
        for d in detunes:
            f = f0 * (1.0 + d)
            w = 2.0 * math.pi * f * t
            # Rich band-limited warm wave (fundamental + 2nd + 3rd + soft 5th)
            voice = np.sin(w) + 0.42 * np.sin(2.0 * w) + 0.22 * np.sin(3.0 * w) + 0.08 * np.sin(5.0 * w)
            pan = -0.35 + 0.70 * ((idx % max(1, len(midi_notes))) / max(1, len(midi_notes) - 1))
            if d < 0:
                pan = max(-0.8, pan - 0.22)
            elif d > 0:
                pan = min(0.8, pan + 0.22)
            gl, gr = sound_design._constant_power_pan(pan)
            left += voice * float(gl)
            right += voice * float(gr)
    scale = 1.0 / max(1.0, len(midi_notes) * len(detunes) * 1.4)
    left *= scale
    right *= scale
    nyq = 0.5 * sr
    sos = butter(2, min(0.92, max(120.0, cutoff_hz) / nyq), btype="low", output="sos")
    left = sosfilt(sos, left)
    right = sosfilt(sos, right)
    # Smooth chord envelope
    att = max(1, min(n // 4, int(0.045 * sr)))
    rel = max(1, min(n // 3, int(0.18 * sr)))
    env = np.ones(n, dtype=np.float64)
    env[:att] = np.linspace(0.0, 1.0, att) ** 1.3
    env[-rel:] = np.linspace(1.0, 0.0, rel) ** 1.4
    return np.stack([left * env, right * env], axis=1).astype(np.float32)


def _synth_reese_segment(freq_hz: float, dur_s: float, sr: int, lfo_hz: float = 0.65, open_filter: float = 1.0) -> np.ndarray:
    """Deep dark stereo Reese bass with moving low-pass warmth."""
    n = max(32, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    # Detuned bandlimited sawtooth pair (6 harmonics)
    l_sig = np.zeros(n, dtype=np.float64)
    r_sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 8):
        amp = 1.0 / k
        l_sig += amp * np.sin(2.0 * math.pi * (freq_hz * 0.992) * k * t)
        l_sig += 0.7 * amp * np.sin(2.0 * math.pi * (freq_hz * 1.008) * k * t)
        r_sig += amp * np.sin(2.0 * math.pi * (freq_hz * 1.009) * k * t)
        r_sig += 0.7 * amp * np.sin(2.0 * math.pi * (freq_hz * 0.991) * k * t)
    nyq = 0.5 * sr
    fc_lo = min(0.45, (180.0 + 180.0 * open_filter) / nyq)
    fc_hi = min(0.85, (520.0 + 950.0 * open_filter) / nyq)
    b_lo = sosfilt(butter(2, fc_lo, btype="low", output="sos"), np.stack([l_sig, r_sig], axis=1), axis=0)
    b_hi = sosfilt(butter(2, fc_hi, btype="low", output="sos"), np.stack([l_sig, r_sig], axis=1), axis=0)
    lfo = (0.5 + 0.5 * np.sin(2.0 * math.pi * lfo_hz * t))[:, None]
    out = b_lo * (1.0 - lfo) + b_hi * lfo
    # Keep sub mono-focused while upper harmonics stay wide
    sub = np.sin(2.0 * math.pi * freq_hz * t) * 0.75
    out[:, 0] = np.tanh((out[:, 0] * 0.6 + sub) * 1.6) / math.tanh(1.6)
    out[:, 1] = np.tanh((out[:, 1] * 0.6 + sub) * 1.6) / math.tanh(1.6)
    att = max(1, min(n // 5, int(0.015 * sr)))
    rel = max(1, min(n // 5, int(0.04 * sr)))
    out[:att] *= np.linspace(0.0, 1.0, att)[:, None]
    out[-rel:] *= np.linspace(1.0, 0.0, rel)[:, None]
    return out.astype(np.float32)


def _compute_analysis_metadata(audio: np.ndarray, sr: int, bpm: float, beats_abs: np.ndarray,
                               strength_abs: np.ndarray, kinds_abs: np.ndarray,
                               downbeats_abs: np.ndarray, phrases_abs: np.ndarray,
                               drop_t: float, style: str, mood: str, seed: int) -> dict:
    """Build exact ground-truth analyzer metadata matching editor_ai / picker / sections."""
    n = len(audio)
    dur = n / float(sr)
    mono = audio.mean(axis=1).astype(np.float64)

    # 0.5 s RMS bins in dB (same convention as editor_ai.frame_rms_db)
    step_rms = max(1, int(round(0.5 * sr)))
    n_rms = max(1, n // step_rms)
    rms_db = np.empty(n_rms, dtype=np.float64)
    for i in range(n_rms):
        seg = mono[i * step_rms:(i + 1) * step_rms]
        val = float(np.sqrt(np.mean(seg * seg)) + 1e-12)
        rms_db[i] = max(-99.0, 20.0 * math.log10(val))

    # 100 Hz accent map (energy, bass, vocal, pause) for sections.drop_buildup_score & song_sections
    hz = 100.0
    hop = max(1, int(round(sr / hz)))
    n_acc = max(1, n // hop)
    trimmed = mono[:n_acc * hop].reshape(n_acc, hop)
    raw_en = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    en_scale = float(np.percentile(raw_en, 98)) + 1e-9
    energy_100 = np.clip(raw_en / en_scale, 0.0, 1.0).astype(np.float32)

    nyq = 0.5 * sr
    sos_bass = butter(2, min(0.45, 160.0 / nyq), btype="low", output="sos")
    bass_sig = sosfilt(sos_bass, mono)[:n_acc * hop].reshape(n_acc, hop)
    raw_bass = np.sqrt(np.mean(bass_sig * bass_sig, axis=1))
    bass_scale = float(np.percentile(raw_bass, 98)) + 1e-9
    bass_100 = np.clip(raw_bass / bass_scale, 0.0, 1.0).astype(np.float32)

    pause_100 = (energy_100 < 0.08).astype(np.float32)
    vocal_100 = np.zeros(n_acc, dtype=np.float32)

    sections_abs = []
    if 0.2 < drop_t < dur - 0.2:
        sections_abs.append((0.0, round(drop_t, 4), "build"))
        sections_abs.append((round(drop_t, 4), round(dur, 4), "drop"))
    else:
        sections_abs.append((0.0, round(dur, 4), "drop"))

    return {
        "audio": audio,
        "sr": int(sr),
        "dur": float(dur),
        "start": 0.0,
        "L": float(dur),
        "fixed": True,
        "bpm": float(bpm),
        "period": 60.0 / float(bpm),
        "beats_abs": beats_abs,
        "beats": beats_abs.copy(),
        "strength_abs": strength_abs,
        "strength": strength_abs.copy(),
        "kinds_abs": kinds_abs,
        "kinds": kinds_abs.copy(),
        "downbeats_abs": downbeats_abs,
        "downbeats": downbeats_abs.copy(),
        "phrases_abs": phrases_abs,
        "phrases": phrases_abs.copy(),
        "drop_abs": float(drop_t),
        "drop": float(drop_t),
        "sections_abs": sections_abs,
        "sections": list(sections_abs),
        "rms": rms_db,
        "acc": {
            "energy": energy_100,
            "bass": bass_100,
            "vocal": vocal_100,
            "pause": pause_100,
        },
        "mood": mood,
        "style": style,
        "seed": int(seed),
        "generated": True,
        "path": None,
    }


def generate_starter_track(
    style_name: str = "velocity_flow",
    duration_s: float = 18.0,
    bpm: float | None = None,
    seed: int = 0,
    sr: int = 48000,
) -> dict:
    """Generate a punchy, musical, beat-accurate procedural stereo starter track.

    Supports 4 distinct short-form edit styles:
    - ``hard_phonk``: Memphis/drift cowbell riff + saturated 808 + slamming kick/hat grid.
    - ``dark_aura``: Deep stereo Reese bass + ominous minor pad + sub-heavy stomp drop.
    - ``velocity_flow``: Crisp trap/electronic bounce + bright pluck hooks + clear buildup->drop.
    - ``cinematic_emotional``: Lush warm minor/major chord progression + heartbeat pulse + soaring swell.

    Returns a complete music dict containing 48 kHz stereo ``float32`` PCM (``audio``)
    mastered to -14 LUFS / -1.0 dBFS true peak AND exact ground-truth beat, downbeat,
    phrase, drop, RMS, and accent-map metadata.
    """
    duration_s = float(duration_s)
    if not math.isfinite(duration_s) or duration_s < 2.0 or sr <= 0:
        raise ValueError("duration_s must be >= 2.0 and sr must be positive")

    style = normalize_starter_style(style_name)
    cfg = _STYLE_DEFAULTS[style]
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    if bpm is None:
        lo_b, hi_b = cfg["bpm_range"]
        # Seed-varied musical tempo around default
        bpm_val = float(cfg["default_bpm"] + rng.integers(-4, 5))
        bpm_val = float(np.clip(bpm_val, lo_b, hi_b))
    else:
        bpm_val = float(np.clip(float(bpm), 65.0, 185.0))

    beat_s = 60.0 / bpm_val
    bar_s = 4.0 * beat_s
    n_total = int(round(duration_s * sr))

    # Choose drop on a bar downbeat cleanly inside the sweet 22%-38% edit window
    ideal_drop = duration_s * 0.30
    drop_bar = max(1, int(round(ideal_drop / bar_s)))
    drop_t = drop_bar * bar_s
    # Keep drop strictly inside [0.18*dur, 0.44*dur] even for very short or slow tracks
    if drop_t > duration_s * 0.44 and drop_bar > 1:
        drop_bar = max(1, int(math.floor(duration_s * 0.40 / bar_s)))
        drop_t = drop_bar * bar_s
    if drop_t < duration_s * 0.16:
        drop_bar += 1
        drop_t = min(duration_s * 0.42, drop_bar * bar_s)
    # Final clamp onto exact beat grid if bar was too long for short durations
    if drop_t > duration_s * 0.45:
        drop_beats = max(2, int(round((duration_s * 0.30) / beat_s)))
        drop_t = drop_beats * beat_s

    # Exact ground-truth rhythmic grid
    n_beats = int(math.floor((duration_s - 1e-6) / beat_s)) + 1
    beats_abs = np.arange(n_beats, dtype=np.float64) * beat_s
    beats_abs = beats_abs[beats_abs < duration_s - 0.02]
    downbeats_abs = beats_abs[::4].copy()

    # Phrase boundaries: start, drop, and every 4 bars (or 2 bars on short edits)
    phrase_bars = 4 if duration_s >= 14.0 else 2
    phrases = {0.0, round(drop_t, 6)}
    t_ph = drop_t + phrase_bars * bar_s
    while t_ph < duration_s - 0.8:
        phrases.add(round(t_ph, 6))
        t_ph += phrase_bars * bar_s
    phrases_abs = np.array(sorted(phrases), dtype=np.float64)

    # Pre-drop breath/cut (~0.45 beat before drop on energetic styles)
    pre_cut_s = (0.45 * beat_s) if style != "cinematic_emotional" else (0.18 * beat_s)
    cut_start = max(0.0, drop_t - pre_cut_s)

    # Render stereo stems
    drums = np.zeros((n_total, 2), dtype=np.float32)
    bass = np.zeros((n_total, 2), dtype=np.float32)
    music = np.zeros((n_total, 2), dtype=np.float32)
    fx_bus = np.zeros((n_total, 2), dtype=np.float32)

    # Pre-synthesize kit
    kick = _drum_kick(sr, punch=1.25 if style == "hard_phonk" else (0.95 if style != "cinematic_emotional" else 0.72))
    snare = _drum_snare(sr, rng, tight=(style != "cinematic_emotional"))
    ch_hat = _drum_hat(sr, rng, open_hat=False)
    oh_hat = _drum_hat(sr, rng, open_hat=True)

    # Musical key transpose by seed (-3..+4 semitones)
    transpose = int(rng.integers(-3, 5))

    # Build ground-truth beat strengths and kinds
    strength_abs = np.empty(len(beats_abs), dtype=np.float64)
    kinds_list = []

    for bi, bt in enumerate(beats_abs):
        in_drop = bt >= drop_t - 1e-4
        is_drop_beat = abs(bt - drop_t) < 0.04
        b_in_bar = bi % 4
        if is_drop_beat:
            strength_abs[bi] = 1.0
            kinds_list.append("drop")
        elif in_drop:
            strength_abs[bi] = 0.92 if b_in_bar == 0 else (0.84 if b_in_bar == 2 else 0.68)
            kinds_list.append("kick" if b_in_bar in (0, 2) else "snare")
        else:
            strength_abs[bi] = 0.48 if b_in_bar == 0 else 0.34
            kinds_list.append("kick" if b_in_bar == 0 else "hat")

    # ------------------------------------------------------------------
    # Style-Specific Musical Arrangement
    # ------------------------------------------------------------------
    if style == "hard_phonk":
        # Dark F-Phrygian / minor key
        root_bass = 30 + transpose  # ~F#1 (46 Hz)
        bass_prog = [root_bass, root_bass, root_bass + 1, root_bass - 2]
        # Iconic rhythmic Phonk cowbell riff (16th-note steps inside a bar)
        cowbell_base = 66 + transpose
        riff_patterns = [
            [(0, 0), (3, 3), (6, 7), (8, 8), (10, 7), (12, 3), (14, 1)],
            [(0, 0), (2, 7), (4, 8), (6, 7), (8, 3), (10, 5), (12, 3), (14, 1)],
        ]
        riff = riff_patterns[int(rng.integers(0, len(riff_patterns)))]
        step_s = beat_s / 4.0

        # Intro buildup: filtered cowbell hook + rising snare roll + riser
        t_cur = 0.0
        bar_idx = 0
        while t_cur < duration_s - 0.05:
            in_drop = t_cur >= drop_t - 1e-4
            root = bass_prog[bar_idx % len(bass_prog)]
            # Cowbell melody
            for step, semi in riff:
                ts = t_cur + step * step_s
                if ts >= duration_s - 0.05:
                    break
                if (not in_drop) and ts >= cut_start:
                    continue
                cb = _synth_cowbell(_midi_hz(cowbell_base + semi), step_s * 2.1, sr)
                g = 0.42 if in_drop else (0.19 + 0.10 * (ts / max(drop_t, 0.1)))
                _place(music, cb, int(round(ts * sr)), gain=g)

            # Drop groove: slamming 808 + kick + snare + rolling trap hats
            if in_drop:
                kick_steps = (0, 3, 6, 10) if (bar_idx % 2 == 0) else (0, 3, 8, 10, 14)
                for ks in kick_steps:
                    ts = t_cur + ks * step_s
                    if ts < duration_s - 0.04:
                        _place(drums, kick, int(round(ts * sr)), gain=0.88)
                for ss in (4, 12):
                    ts = t_cur + ss * step_s
                    if ts < duration_s - 0.04:
                        _place(drums, snare, int(round(ts * sr)), gain=0.72)
                # 8th-note hats + trap 16th/32nd rolls near end of bar
                for hs in range(16):
                    ts = t_cur + hs * step_s
                    if ts >= duration_s - 0.03:
                        break
                    if hs % 2 == 0 or hs >= 12:
                        vel = 0.34 if hs % 4 == 0 else (0.24 if hs < 12 else 0.30)
                        _place(drums, oh_hat if hs == 14 else ch_hat, int(round(ts * sr)), gain=vel)
                # Saturated 808 pattern locking with kicks
                for idx_k, ks in enumerate((0, 6, 10)):
                    ts = t_cur + ks * step_s
                    if ts >= duration_s - 0.06:
                        break
                    note_semi = root + (12 if (idx_k == 2 and bar_idx % 2 == 1) else 0)
                    glide = _midi_hz(root) if note_semi != root else None
                    n808 = _synth_808_note(_midi_hz(note_semi), step_s * 5.2, sr, drive=2.6, glide_from=glide)
                    _place(bass, n808, int(round(ts * sr)), gain=0.78)
            else:
                # Quiet buildup: subtle pulse kick on downbeats + accelerating snare roll before drop
                if t_cur < cut_start:
                    _place(drums, kick, int(round(t_cur * sr)), gain=0.30)
                if t_cur + bar_s >= cut_start - 0.05:
                    # Accelerating build roll in last bar before drop
                    for hs in range(16):
                        ts = t_cur + hs * step_s
                        if ts >= cut_start:
                            break
                        if hs >= 8 or hs % 2 == 0:
                            g_roll = 0.14 + 0.36 * (hs / 15.0)
                            _place(drums, snare, int(round(ts * sr)), gain=g_roll)

            t_cur += bar_s
            bar_idx += 1

        # Filter intro music stem slightly so the drop opens explosively
        d_samp = min(n_total, int(round(drop_t * sr)))
        if d_samp > 64:
            sos_intro = butter(2, min(0.45, 1300.0 / (0.5 * sr)), btype="low", output="sos")
            music[:d_samp] = sosfilt(sos_intro, music[:d_samp], axis=0).astype(np.float32) * 0.72

    elif style == "dark_aura":
        # Haunting C# minor / D minor dark aura progression: i - VI - iv - V
        root_b = 33 + transpose  # ~A1/F1 sub register
        chords = [
            [root_b + 12, root_b + 15, root_b + 19, root_b + 24],
            [root_b + 8, root_b + 12, root_b + 15, root_b + 20],
            [root_b + 10, root_b + 14, root_b + 17, root_b + 22],
            [root_b + 7, root_b + 11, root_b + 14, root_b + 19],
        ]
        roots = [root_b, root_b - 4, root_b - 2, root_b - 5]
        step_s = beat_s / 4.0

        t_cur = 0.0
        bar_idx = 0
        while t_cur < duration_s - 0.05:
            in_drop = t_cur >= drop_t - 1e-4
            chord = chords[bar_idx % len(chords)]
            root = roots[bar_idx % len(roots)]
            seg_dur = min(bar_s, duration_s - t_cur)

            # Atmospheric dark pad throughout (quieter & darker in intro, wide & bright on drop)
            pad = _synth_pad_chord(chord, seg_dur + 0.12, sr, cutoff_hz=2600.0 if in_drop else 900.0, warm=False)
            _place(music, pad, int(round(t_cur * sr)), gain=0.46 if in_drop else 0.28)

            # Haunting top bell/pluck motif
            motif = [(0, 24), (6, 22), (10, 19), (14, 15)]
            for st_i, off in motif:
                ts = t_cur + st_i * step_s
                if ts >= duration_s - 0.05:
                    break
                if (not in_drop) and ts >= cut_start:
                    continue
                plk = _synth_pluck(_midi_hz(root + off), beat_s * 1.1, sr, bright=0.65 if in_drop else 0.35)
                _place(music, plk, int(round(ts * sr)), gain=0.28 if in_drop else 0.16)

            if in_drop:
                # Deep stereo Reese bass + heavy cinematic half-time stomp
                reese = _synth_reese_segment(_midi_hz(root), seg_dur, sr, lfo_hz=0.75, open_filter=1.0)
                _place(bass, reese, int(round(t_cur * sr)), gain=0.68)
                for ks in (0, 6, 10):
                    ts = t_cur + ks * step_s
                    if ts < duration_s - 0.04:
                        _place(drums, kick, int(round(ts * sr)), gain=0.84)
                # Heavy half-time snare on beat 3 (step 8)
                ts_sn = t_cur + 8 * step_s
                if ts_sn < duration_s - 0.04:
                    _place(drums, snare, int(round(ts_sn * sr)), gain=0.76)
                for hs in range(0, 16, 2):
                    ts = t_cur + hs * step_s
                    if ts < duration_s - 0.03:
                        _place(drums, ch_hat, int(round(ts * sr)), gain=0.22 if hs % 4 == 0 else 0.14)
            else:
                # Dark heartbeat sub pulse in intro
                if t_cur < cut_start:
                    sub_p = _synth_808_note(_midi_hz(root), beat_s * 1.4, sr, drive=1.3)
                    _place(bass, sub_p, int(round(t_cur * sr)), gain=0.22)
                    _place(drums, ch_hat, int(round((t_cur + 2 * beat_s) * sr)), gain=0.14)

            t_cur += bar_s
            bar_idx += 1

    elif style == "velocity_flow":
        # Energetic modern trap / electronic bounce: i - VII - VI - VII
        root_b = 34 + transpose  # ~Bb1
        roots = [root_b, root_b - 2, root_b - 4, root_b - 2]
        chords = [
            [root_b + 12, root_b + 15, root_b + 19],
            [root_b + 10, root_b + 14, root_b + 17],
            [root_b + 8, root_b + 12, root_b + 15],
            [root_b + 10, root_b + 14, root_b + 19],
        ]
        arp_steps = [0, 3, 6, 8, 10, 12, 14]
        step_s = beat_s / 4.0

        t_cur = 0.0
        bar_idx = 0
        while t_cur < duration_s - 0.05:
            in_drop = t_cur >= drop_t - 1e-4
            root = roots[bar_idx % len(roots)]
            chord = chords[bar_idx % len(chords)]
            seg_dur = min(bar_s, duration_s - t_cur)

            # Bright chord stabs + bouncy arpeggio
            stab = _synth_pad_chord(chord, beat_s * 1.6, sr, cutoff_hz=4200.0 if in_drop else 1400.0, warm=True)
            _place(music, stab, int(round(t_cur * sr)), gain=0.38 if in_drop else 0.22)
            for idx_a, st_i in enumerate(arp_steps):
                ts = t_cur + st_i * step_s
                if ts >= duration_s - 0.04:
                    break
                if (not in_drop) and ts >= cut_start:
                    continue
                note = chord[idx_a % len(chord)] + (12 if idx_a % 3 == 2 else 0)
                plk = _synth_pluck(_midi_hz(note), step_s * 1.9, sr, bright=0.85 if in_drop else 0.45)
                _place(music, plk, int(round(ts * sr)), gain=0.34 if in_drop else 0.18)

            if in_drop:
                # Crisp velocity bounce drum grid
                for ks in (0, 3, 6, 10, 14) if (bar_idx % 2 == 1) else (0, 6, 10):
                    ts = t_cur + ks * step_s
                    if ts < duration_s - 0.04:
                        _place(drums, kick, int(round(ts * sr)), gain=0.88)
                for ss in (4, 12):
                    ts = t_cur + ss * step_s
                    if ts < duration_s - 0.04:
                        _place(drums, snare, int(round(ts * sr)), gain=0.74)
                for hs in range(16):
                    ts = t_cur + hs * step_s
                    if ts >= duration_s - 0.03:
                        break
                    if hs % 2 == 0 or hs in (11, 13, 15):
                        _place(drums, oh_hat if hs == 6 else ch_hat, int(round(ts * sr)), gain=0.30 if hs % 4 == 0 else 0.22)
                # Bouncy 808 bassline
                for ks, semi_off in ((0, 0), (6, 0), (10, 7), (14, 0)):
                    ts = t_cur + ks * step_s
                    if ts < duration_s - 0.05:
                        n808 = _synth_808_note(_midi_hz(root + semi_off), step_s * 3.8, sr, drive=1.9)
                        _place(bass, n808, int(round(ts * sr)), gain=0.72)
            else:
                if t_cur < cut_start:
                    for hs in (0, 4, 8, 12):
                        ts = t_cur + hs * step_s
                        if ts < cut_start:
                            _place(drums, ch_hat, int(round(ts * sr)), gain=0.16)
                if t_cur + bar_s >= cut_start - 0.05:
                    for hs in range(8, 16):
                        ts = t_cur + hs * step_s
                        if ts < cut_start:
                            _place(drums, snare, int(round(ts * sr)), gain=0.18 + 0.34 * ((hs - 8) / 7.0))

            t_cur += bar_s
            bar_idx += 1

    else:  # cinematic_emotional
        # Lush warm progression: vi - IV - I - V (C major / A minor)
        base_m = 57 + transpose  # A3
        chords = [
            [base_m - 12, base_m, base_m + 3, base_m + 7, base_m + 12],       # Am9-ish
            [base_m - 16, base_m - 4, base_m, base_m + 5, base_m + 12],       # Fmaj7
            [base_m - 9, base_m + 3, base_m + 7, base_m + 12, base_m + 15],   # C
            [base_m - 14, base_m - 2, base_m + 2, base_m + 7, base_m + 10],   # G
        ]
        roots = [base_m - 24, base_m - 28, base_m - 21, base_m - 26]
        melody = [12, 15, 14, 12, 7, 10, 12, 15]

        t_cur = 0.0
        bar_idx = 0
        while t_cur < duration_s - 0.05:
            in_drop = t_cur >= drop_t - 1e-4
            chord = chords[bar_idx % len(chords)]
            root = roots[bar_idx % len(roots)]
            seg_dur = min(bar_s, duration_s - t_cur)

            # Warm piano/pad chords blooming wide at the emotional swell/drop
            pad = _synth_pad_chord(chord, seg_dur + 0.25, sr, cutoff_hz=3800.0 if in_drop else 1250.0, warm=True)
            _place(music, pad, int(round(t_cur * sr)), gain=0.62 if in_drop else 0.30)

            # Expressive top piano/bell notes on beats 1 and 3
            for b_off in (0, 2):
                ts = t_cur + b_off * beat_s
                if ts >= duration_s - 0.08:
                    break
                note = base_m + melody[(bar_idx * 2 + b_off // 2) % len(melody)]
                plk = _synth_pluck(_midi_hz(note), beat_s * 1.9, sr, bright=0.52 if in_drop else 0.28)
                _place(music, plk, int(round(ts * sr)), gain=0.34 if in_drop else 0.20)

            if in_drop:
                # Warm deep sub + emotional cinematic drum pulse
                sub = _synth_808_note(_midi_hz(root), seg_dur, sr, drive=1.2)
                _place(bass, sub, int(round(t_cur * sr)), gain=0.58)
                for b_off, g_k in ((0, 0.72), (1.5, 0.42), (2.0, 0.56)):
                    ts = t_cur + b_off * beat_s
                    if ts < duration_s - 0.05:
                        _place(drums, kick, int(round(ts * sr)), gain=g_k)
                ts_sn = t_cur + 2.0 * beat_s
                if ts_sn < duration_s - 0.05:
                    _place(drums, snare, int(round(ts_sn * sr)), gain=0.45)
            else:
                # Subtle intimate heartbeat pulse during intro
                for b_off, g_h in ((0.0, 0.24), (0.35, 0.14), (2.0, 0.24), (2.35, 0.14)):
                    ts = t_cur + b_off * beat_s
                    if ts < cut_start:
                        _place(drums, kick, int(round(ts * sr)), gain=g_h)

            t_cur += bar_s
            bar_idx += 1

    # Add cohesive riser leading into drop + tight impact on the drop
    riser_dur = min(2.0 if style != "cinematic_emotional" else 1.8, max(0.0, cut_start - 0.05))
    if riser_dur >= 0.45:
        riser = sound_design.synth_riser(riser_dur, sr=sr, style=style, rng=rng)
        _place(fx_bus, riser, int(round((cut_start - riser_dur) * sr)), gain=0.36 if style != "cinematic_emotional" else 0.28)
    drop_imp = sound_design.synth_bass_impact(
        0.70 if style in ("dark_aura", "cinematic_emotional") else 0.58,
        sr=sr,
        punch=1.15 if style == "hard_phonk" else (0.95 if style != "cinematic_emotional" else 0.72),
        rng=rng,
    )
    _place(fx_bus, drop_imp, int(round(drop_t * sr)), gain=0.52 if style != "cinematic_emotional" else 0.40)

    # Clear pre-drop breath on drums & bass for unmistakable drop contrast
    c0 = int(round(cut_start * sr))
    c1 = int(round(drop_t * sr))
    if c1 > c0 + 16 and style != "cinematic_emotional":
        fade_n = min(c1 - c0, int(0.015 * sr))
        drums[c0:c1] = 0.0
        bass[c0:c1] = 0.0
        music[c0:c0 + fade_n] *= np.linspace(1.0, 0.15, fade_n, dtype=np.float32)[:, None]
        music[c0 + fade_n:c1] *= 0.15

    # Sum stems and shape gentle fade-in / fade-out
    raw_mix = drums + bass + music + fx_bus
    raw_mix = sound_design._edge_fade(raw_mix, fade_in_s=0.025, fade_out_s=min(0.35, duration_s * 0.06), sr=sr)

    # Master to broadcast -14 LUFS / -1.0 dBFS true peak
    mastered = sound_design.master_audio(
        raw_mix,
        sr=sr,
        target_lufs=-14.0,
        true_peak_db=-1.0,
        highpass_hz=30.0,
    )

    return _compute_analysis_metadata(
        audio=mastered,
        sr=sr,
        bpm=bpm_val,
        beats_abs=beats_abs,
        strength_abs=strength_abs,
        kinds_abs=np.array(kinds_list),
        downbeats_abs=downbeats_abs,
        phrases_abs=phrases_abs,
        drop_t=drop_t,
        style=style,
        mood=cfg["mood"],
        seed=int(seed),
    )
