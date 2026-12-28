"""Interactive Telegram UX components: inline menus, live progress, delivery cards, and queue management.

Pure, stateless UI builders and callback parsers with strict Telegram Bot API bounds:
- Every ``callback_data`` stays within 64 UTF-8 bytes.
- Delivery captions stay within 1000 characters.
- All new callbacks use the ``ux:`` namespace so legacy ``link:`` / ``hq:`` / ``del:`` /
  ``again:`` callbacks remain 100% collision-free and backwards-compatible.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

UX_PREFIX = "ux:"
MAX_CALLBACK_BYTES = 64
MAX_CAPTION_LEN = 1000

STYLE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("auto", "🤖 Auto-Learn from Top Edits"),
    ("clean", "🧊 Clean / Minimal FX"),
    ("dynamic", "⚡ Fast / Dynamic Pace"),
    ("smooth", "🎬 Smooth / Story Pace"),
)

STYLE_CUSTOM_HINT = (
    "💡 Tip: type ANY style in your prompt (e.g. opium, twixtor, jugg, documentary, Y2K) "
    "or send edit links with /learn to study that style."
)

FORMAT_OPTIONS: tuple[tuple[str, str], ...] = (
    ("vertical", "📱 9:16 Vertical"),
    ("landscape", "🖥️ 16:9 Landscape"),
    ("auto", "🔄 Auto"),
)

LENGTH_OPTIONS: tuple[tuple[str, str], ...] = (
    ("8", "8s"),
    ("15", "15s"),
    ("20", "20s"),
    ("30", "30s"),
    ("45", "45s"),
)

PLATFORM_OPTIONS: tuple[tuple[str, str], ...] = (
    ("all", "🌐 All · smart priority"),
    ("tiktok", "🎵 TikTok"),
    ("youtube", "▶️ YouTube"),
    ("instagram", "📸 Instagram"),
)

MUSIC_OPTIONS: tuple[tuple[str, str], ...] = (
    ("trending", "🎵 Match trends in my library"),
    ("library", "🎧 Local Library"),
    ("nomusic", "🔇 No Music"),
)

QUALITY_OPTIONS: tuple[tuple[str, str], ...] = (
    ("fast", "⚡ Fast (1 cut)"),
    ("director", "🎬 Director (2 cuts · A/B)"),
    ("masterpiece", "🏆 Masterpiece (4 cuts)"),
)

QUALITY_TO_CANDIDATES: dict[str, int] = {
    "fast": 1,
    "director": 2,
    "masterpiece": 4,
}

QUALITY_MODE_HINT = (
    "💡 Fast renders 1 full cut for quickest turnaround; Director compares 2 cuts (A/B); "
    "Masterpiece compares 4 cuts."
)

MENU_SECTIONS: tuple[str, ...] = ("main", "style", "format", "length", "platforms", "music", "quality")

REMIX_PRESETS: dict[str, dict[str, Any]] = {
    "faster": {
        "label": "⚡ Faster",
        "overrides": {"pace": "fast", "style": "dynamic"},
        "toast": "Queued faster dynamic remix",
    },
    "cinematic": {
        "label": "🎬 Smooth/Story",
        "overrides": {"pace": "slow", "style": "smooth"},
        "toast": "Queued smooth story remix",
    },
    "flip_format": {
        "label": "🔄 Flip Format",
        "overrides": {"flip_format": True},
        "toast": "Queued format-flipped remix",
    },
}

DEFAULT_PROGRESS_STAGES: tuple[tuple[str, str], ...] = (
    ("search", "Search TT/IG/YT"),
    ("music", "Trending Song & Vibe"),
    ("director", "AI Director Plan"),
    ("render", "GPU FX & Render"),
    ("master", "Mastering & Upload"),
)

_SECTION_MAP: dict[str, tuple[str, tuple[tuple[str, str], ...], int]] = {
    "style": ("🎨 Edit Direction & Style Learning", STYLE_OPTIONS, 1),
    "format": ("📐 Select Video Format", FORMAT_OPTIONS, 2),
    "length": ("⏱ Select Target Length", LENGTH_OPTIONS, 3),
    "platforms": ("🌐 Select Discovery Platforms", PLATFORM_OPTIONS, 2),
    "music": ("🎵 Select Music Mode", MUSIC_OPTIONS, 1),
    "quality": ("⚡ Speed & Quality Mode", QUALITY_OPTIONS, 1),
}

_OPTION_LABELS: dict[str, dict[str, str]] = {
    section: dict(opts) for section, (_, opts, _) in _SECTION_MAP.items()
}


def _safe_cb(data: str) -> str:
    """Ensure callback_data is strictly <= 64 UTF-8 bytes."""
    raw = str(data or "").encode("utf-8")
    if len(raw) <= MAX_CALLBACK_BYTES:
        return data
    # Truncate cleanly on UTF-8 character boundary
    return raw[:MAX_CALLBACK_BYTES].decode("utf-8", "ignore")


def _btn(text: str, callback_data: str) -> dict[str, str]:
    return {"text": str(text), "callback_data": _safe_cb(callback_data)}


def _chunk(items: Sequence[dict[str, str]], per_row: int) -> list[list[dict[str, str]]]:
    n = max(1, int(per_row))
    return [list(items[i:i + n]) for i in range(0, len(items), n)]


def _current_setting(cfg: Mapping[str, Any] | None, section: str) -> str:
    c = cfg or {}
    if section == "style":
        val = str(c.get("style") or c.get("style_preset") or "auto").strip().casefold()
        return val or "auto"
    if section == "format":
        val = str(c.get("format") or "auto").strip().casefold()
        return val if val in _OPTION_LABELS["format"] else "auto"
    if section == "length":
        try:
            length_i = int(round(float(c.get("length", 30))))
        except (TypeError, ValueError):
            length_i = 30
        val = str(length_i)
        return val if val in _OPTION_LABELS["length"] else "30"
    if section == "platforms":
        val = str(c.get("platforms") or "all").strip().casefold()
        return val if val in _OPTION_LABELS["platforms"] else "all"
    if section == "music":
        explicit = str(c.get("music_mode") or "").strip().casefold()
        if explicit in _OPTION_LABELS["music"]:
            return explicit
        if c.get("automusic", True) is False:
            return "nomusic"
        if c.get("allow_online_trending", True) is False:
            return "library"
        return "trending"
    if section == "quality":
        explicit = str(c.get("quality_mode") or c.get("quality") or "").strip().casefold()
        if explicit == "quick":
            explicit = "fast"
        if explicit in _OPTION_LABELS["quality"]:
            return explicit
        cand = c.get("candidates")
        if type(cand) is int:
            if cand == 1:
                return "fast"
            if cand == 4:
                return "masterpiece"
        return "director"
    return ""


def _short_label(section: str, value: str) -> str:
    return _OPTION_LABELS.get(section, {}).get(value, value)


def _fmt_clock(seconds: float) -> str:
    try:
        s = max(0, int(round(float(seconds or 0.0))))
    except (TypeError, ValueError):
        s = 0
    mins, secs = divmod(s, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def build_main_menu(
    cfg: Mapping[str, Any] | None = None,
    *,
    queue_count: int = 0,
    active_job: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build the top-level interactive Telegram settings & control menu.

    Returns ``(message_text, reply_markup)``.
    """
    style = _current_setting(cfg, "style")
    fmt = _current_setting(cfg, "format")
    length = _current_setting(cfg, "length")
    platforms = _current_setting(cfg, "platforms")
    music = _current_setting(cfg, "music")
    quality = _current_setting(cfg, "quality")

    lines = [
        "🎛️ EditorAI Control Center",
        "",
        f"• Style: {_short_label('style', style)}",
        f"• Format: {_short_label('format', fmt)}",
        f"• Length: {length}s",
        f"• Platforms: {_short_label('platforms', platforms)}",
        f"• Music: {_short_label('music', music)}",
        f"• Speed/Quality: {_short_label('quality', quality)}",
    ]
    if active_job:
        lines.append(f"• Active: {str(active_job)[:60]}")
    if queue_count > 0:
        lines.append(f"• Queued: {int(queue_count)} job(s)")
    lines.append("")
    lines.append(STYLE_CUSTOM_HINT)
    lines.append("Tap any option below or send a name/prompt to start editing.")

    q_badge = f" ({int(queue_count)})" if queue_count > 0 else ""
    cut_count = QUALITY_TO_CANDIDATES.get(quality, 2)
    cut_word = "cut" if cut_count == 1 else "cuts"
    keyboard = {
        "inline_keyboard": [
            [
                _btn(f"🎨 Style: {style}", "ux:nav:style"),
                _btn(f"📐 Format: {fmt}", "ux:nav:format"),
            ],
            [
                _btn(f"⏱ Length: {length}s", "ux:nav:length"),
                _btn(f"🌐 Platforms: {platforms}", "ux:nav:platforms"),
            ],
            [
                _btn(f"🎵 Music: {music}", "ux:nav:music"),
                _btn(f"⚡ Mode: {quality} ({cut_count} {cut_word})", "ux:nav:quality"),
            ],
            [
                _btn("📊 Status", "ux:action:status"),
                _btn(f"📋 Queue{q_badge}", "ux:action:queue"),
                _btn("🩺 Diagnostics", "ux:action:diagnostics"),
            ],
        ]
    }
    return "\n".join(lines), keyboard


def build_settings_keyboard(
    section: str,
    cfg: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build an interactive inline keyboard for a specific settings section.

    Supported sections: ``"main"``, ``"style"``, ``"format"``, ``"length"``,
    ``"platforms"``, ``"music"``, ``"quality"``.
    """
    sec = str(section or "main").strip().casefold()
    if sec == "main" or sec not in _SECTION_MAP:
        return build_main_menu(cfg)

    title, options, cols = _SECTION_MAP[sec]
    active = _current_setting(cfg, sec)
    buttons: list[dict[str, str]] = []
    for val, label in options:
        prefix = "✅ " if val == active else ""
        buttons.append(_btn(f"{prefix}{label}", f"ux:{sec}:{val}"))

    rows = _chunk(buttons, cols)
    rows.append([_btn("⬅️ Back to Menu", "ux:nav:main")])
    text = f"{title}\nCurrent: {_short_label(sec, active)}"
    if sec == "style":
        text += f"\n\n{STYLE_CUSTOM_HINT}"
    elif sec == "quality":
        text += f"\n\n{QUALITY_MODE_HINT}"
    return text, {"inline_keyboard": rows}


def parse_ux_callback(callback_data: str | None) -> dict[str, str] | None:
    """Parse a ``ux:`` inline callback string into structured fields, or None if not ``ux:``."""
    raw = str(callback_data or "").strip()
    if raw in {f"ui:set:platforms:{i}" for i in range(4)}:
        return {"kind":"platforms","value":("all","youtube","tiktok","instagram")[int(raw[-1])]}
    if not raw.startswith(UX_PREFIX):
        return None
    parts = raw[len(UX_PREFIX):].split(":")
    if len(parts) < 2 or not parts[0]:
        return None
    kind = parts[0].casefold()
    if kind == "why" and len(parts)==2 and parts[1]:
        return {"kind":"why","oid":parts[1]}
    if kind in ("nav", "action", "style", "format", "length", "platforms", "music", "quality", "cancel"):
        return {"kind": kind, "value": ":".join(parts[1:]).strip()}
    if kind in ("remix", "rate") and len(parts) >= 3:
        return {"kind": kind, "oid": parts[1].strip(), "value": parts[2].strip()}
    return {"kind": "unknown", "value": ":".join(parts[1:]).strip()}


def apply_menu_callback(
    cfg: Mapping[str, Any] | None,
    callback_data: str,
    *,
    queue_count: int = 0,
    active_job: str | None = None,
) -> dict[str, Any]:
    """Handle a ``ux:`` callback purely without mutating ``cfg``.

    Returns a structured decision dict telling ``Bot.on_button`` whether to save
    the updated ``cfg``, edit the inline menu message, or dispatch a bot action
    (``status``, ``queue``, ``diagnostics``, ``remix``, ``rate``, ``cancel``).
    """
    updated = dict(cfg or {})
    parsed = parse_ux_callback(callback_data)
    if parsed is None:
        return {
            "handled": False,
            "kind": "ignored",
            "changed": False,
            "cfg": updated,
            "section": None,
            "text": None,
            "reply_markup": None,
            "toast": "",
            "action": None,
            "payload": {},
        }

    kind = parsed["kind"]
    val = parsed.get("value", "")

    if kind == "nav":
        sec = val.casefold() if val.casefold() in MENU_SECTIONS else "main"
        if sec == "main":
            text, kb = build_main_menu(updated, queue_count=queue_count, active_job=active_job)
        else:
            text, kb = build_settings_keyboard(sec, updated)
        return {
            "handled": True,
            "kind": "nav",
            "changed": False,
            "cfg": updated,
            "section": sec,
            "text": text,
            "reply_markup": kb,
            "toast": f"Opened {sec} menu",
            "action": None,
            "payload": {"section": sec},
        }

    if kind in _SECTION_MAP:
        norm_val = val.strip().casefold()
        if norm_val not in _OPTION_LABELS[kind]:
            return {
                "handled": True,
                "kind": "unknown",
                "changed": False,
                "cfg": updated,
                "section": kind,
                "text": None,
                "reply_markup": None,
                "toast": f"Unsupported {kind} option",
                "action": None,
                "payload": {},
            }

        prev = _current_setting(updated, kind)
        if kind == "style":
            updated["style"] = norm_val
        elif kind == "format":
            updated["format"] = norm_val
        elif kind == "length":
            updated["length"] = int(norm_val)
        elif kind == "platforms":
            updated["platforms"] = norm_val
        elif kind == "music":
            updated["music_mode"] = norm_val
            updated["automusic"] = norm_val != "nomusic"
            updated["allow_online_trending"] = norm_val == "trending"
        elif kind == "quality":
            updated["quality_mode"] = norm_val
            updated["candidates"] = QUALITY_TO_CANDIDATES.get(norm_val, 2)

        changed = (
            (prev != norm_val)
            or (kind == "music" and "music_mode" not in (cfg or {}))
            or (kind == "quality" and "quality_mode" not in (cfg or {}))
        )
        text, kb = build_settings_keyboard(kind, updated)
        return {
            "handled": True,
            "kind": "setting",
            "changed": changed,
            "cfg": updated,
            "section": kind,
            "text": text,
            "reply_markup": kb,
            "toast": f"{kind.capitalize()} set to {_short_label(kind, norm_val)}"[:180],
            "action": None,
            "payload": {"section": kind, "value": updated["length"] if kind == "length" else norm_val},
        }

    if kind == "action" and val.casefold() in ("status", "queue", "diagnostics"):
        act = val.casefold()
        return {
            "handled": True,
            "kind": "action",
            "changed": False,
            "cfg": updated,
            "section": None,
            "text": None,
            "reply_markup": None,
            "toast": f"Loading {act}…",
            "action": act,
            "payload": {"action": act},
        }

    if kind == "why":
        return {"handled":True, "kind":"why", "changed":False, "cfg":updated,
                "payload":{"oid":parsed["oid"]}, "toast":"", "action":"why"}

    if kind == "remix":
        oid = parsed.get("oid", "")
        preset = val.casefold()
        if not oid or preset not in REMIX_PRESETS:
            return {
                "handled": True,
                "kind": "unknown",
                "changed": False,
                "cfg": updated,
                "section": None,
                "text": None,
                "reply_markup": None,
                "toast": "Unknown remix preset",
                "action": None,
                "payload": {},
            }
        spec = REMIX_PRESETS[preset]
        return {
            "handled": True,
            "kind": "remix",
            "changed": False,
            "cfg": updated,
            "section": None,
            "text": None,
            "reply_markup": None,
            "toast": spec["toast"],
            "action": "remix",
            "payload": {"oid": oid, "preset": preset, "overrides": dict(spec["overrides"])},
        }

    if kind == "rate":
        oid = parsed.get("oid", "")
        try:
            stars = int(val)
        except ValueError:
            stars = 0
        if not oid or not 1 <= stars <= 5:
            return {
                "handled": True,
                "kind": "unknown",
                "changed": False,
                "cfg": updated,
                "section": None,
                "text": None,
                "reply_markup": None,
                "toast": "Invalid rating",
                "action": None,
                "payload": {},
            }
        return {
            "handled": True,
            "kind": "rate",
            "changed": False,
            "cfg": updated,
            "section": None,
            "text": None,
            "reply_markup": None,
            "toast": f"Rated {'⭐' * stars} ({stars}/5)",
            "action": "rate",
            "payload": {"oid": oid, "stars": stars},
        }

    if kind == "cancel" and val:
        return {
            "handled": True,
            "kind": "cancel",
            "changed": False,
            "cfg": updated,
            "section": None,
            "text": None,
            "reply_markup": None,
            "toast": f"Cancelling job {val[:24]}…",
            "action": "cancel",
            "payload": {"job_id": val},
        }

    return {
        "handled": True,
        "kind": "unknown",
        "changed": False,
        "cfg": updated,
        "section": None,
        "text": None,
        "reply_markup": None,
        "toast": "Unknown menu action",
        "action": None,
        "payload": {},
    }


def _resolve_stage_index(stage: str | int, stages: Sequence[tuple[str, str]]) -> int:
    total = len(stages)
    if total == 0:
        return 0
    if isinstance(stage, int) and not isinstance(stage, bool):
        return max(0, min(total, stage - 1 if stage >= 1 else 0))
    key = str(stage or "").strip().casefold()
    if key in ("done", "complete", "completed", "finished"):
        return total
    for idx, (s_key, s_label) in enumerate(stages):
        if key == s_key.casefold() or key == s_label.casefold():
            return idx
    # Keyword matching for free-form stage labels from editor_ai.py
    keyword_map = (
        (0, ("search", "discover", "gather", "footage", "tiktok", "instagram", "download", "prescreen")),
        (1, ("music", "song", "audio", "trending", "beat", "vibe", "soundtrack")),
        (2, ("director", "plan", "style", "blueprint", "montage", "analyz", "select")),
        (3, ("render", "gpu", "fx", "frame", "compos", "cut", "encode")),
        (4, ("master", "lufs", "upload", "deliver", "mux", "send", "final")),
    )
    for idx, words in keyword_map:
        if idx < total and any(w in key for w in words):
            return idx
    return 0


def format_live_progress(
    stage: str | int,
    *,
    percent: float | None = None,
    detail: str = "",
    subject: str = "",
    elapsed_s: float = 0.0,
    job_id: str | None = None,
    stages: Sequence[tuple[str, str]] | None = None,
    bar_width: int = 10,
    cut_index: int | None = None,
    cut_total: int | None = None,
    pass_label: str | None = None,
) -> str:
    """Format a rich live visual progress card with bar, numbered checklist, and elapsed clock."""
    stage_list = tuple(stages) if stages else DEFAULT_PROGRESS_STAGES
    total = len(stage_list)
    active_idx = _resolve_stage_index(stage, stage_list)

    if percent is None or not isinstance(percent, (int, float)) or not math.isfinite(percent):
        pct = 100 if active_idx >= total else int(round(((active_idx + 0.5) / max(1, total)) * 100))
    else:
        pct = max(0, min(100, int(round(float(percent)))))

    width = max(5, min(20, int(bar_width)))
    filled = int(round((pct / 100.0) * width))
    bar = "▓" * filled + "░" * (width - filled)

    header = f"🎬 Editing: {str(subject).strip()[:60]}" if str(subject or "").strip() else "🎬 Editing in progress"
    if job_id:
        header += f"  [#{str(job_id)[:12]}]"

    progress_line = f"{bar} {pct}%"
    if (
        type(cut_index) is int
        and type(cut_total) is int
        and cut_total > 1
        and 1 <= cut_index <= cut_total
    ):
        progress_line += f" · Cut {cut_index}/{cut_total}"
    clean_pass = " ".join(str(pass_label or "").split())[:40]
    if clean_pass:
        progress_line += f" · {clean_pass}"

    lines = [header, progress_line, ""]
    for idx, (_, label) in enumerate(stage_list, start=1):
        zero = idx - 1
        if zero < active_idx or pct >= 100:
            icon = "✅"
        elif zero == active_idx:
            icon = "▶️"
        else:
            icon = "⬜"
        lines.append(f"{idx}. {icon} {label}")

    clean_detail = " ".join(str(detail or "").split())
    if clean_detail:
        lines.append("")
        lines.append(f"💬 {clean_detail[:180]}")

    lines.append(f"⏱ Elapsed: {_fmt_clock(elapsed_s)}")
    return "\n".join(lines)


def build_progress_keyboard(
    job_id: str,
    *,
    allow_cancel: bool = True,
    include_queue_btn: bool = False,
) -> dict[str, Any]:
    """Build inline keyboard for a live progress card (Cancel + optional Queue button)."""
    row: list[dict[str, str]] = []
    clean_id = str(job_id or "").strip()
    if allow_cancel and clean_id:
        row.append(_btn("🛑 Cancel", f"ux:cancel:{clean_id}"))
    if include_queue_btn:
        row.append(_btn("📋 Queue", "ux:action:queue"))
    return {"inline_keyboard": [row] if row else []}


def format_delivery_caption(
    meta: Mapping[str, Any] | None = None,
    *,
    max_len: int = MAX_CAPTION_LEN,
) -> str:
    """Format a scannable Pro Delivery Card caption strictly bounded to ``<= 1000`` chars."""
    m = meta or {}
    cap_limit = max(120, min(MAX_CAPTION_LEN, int(max_len)))

    subject = " ".join(str(m.get("subject") or m.get("title") or "").split())[:70]
    headline = f"✨ {subject} — Edit Ready" if subject else "✨ Edit Ready"
    lines: list[str] = [headline]

    # AI Director style + reason
    style = " ".join(str(m.get("style") or m.get("style_name") or "").split())[:48]
    style_reason = " ".join(str(m.get("style_reason") or m.get("director_reason") or "").split())[:160]
    if style and style_reason:
        lines.append(f"🎬 Director: {style} — {style_reason}")
    elif style:
        lines.append(f"🎬 Director: {style}")
    elif style_reason:
        lines.append(f"🎬 Director: {style_reason}")

    # Trending song + BPM/drop + platform usage
    song = " ".join(str(m.get("song") or m.get("song_title") or "").split())[:90]
    song_bits: list[str] = []
    if song:
        song_bits.append(song)
    bpm = m.get("bpm")
    if isinstance(bpm, (int, float)) and math.isfinite(bpm) and bpm > 0:
        song_bits.append(f"{int(round(bpm))} BPM")
    drop_s = m.get("drop_s") if "drop_s" in m else m.get("drop")
    if isinstance(drop_s, (int, float)) and math.isfinite(drop_s) and drop_s >= 0:
        song_bits.append(f"drop {float(drop_s):.1f}s")
    plats = m.get("song_platforms") or m.get("platforms")
    if isinstance(plats, (list, tuple)) and plats:
        plat_str = "/".join(str(p).upper() if str(p).lower() in ("ig", "yt", "tt") else str(p).capitalize() for p in plats[:3])
        uses = m.get("song_uses") or m.get("uses")
        if isinstance(uses, int) and uses > 0:
            song_bits.append(f"{plat_str} ({uses} edits)")
        else:
            song_bits.append(plat_str)
    elif isinstance(plats, str) and plats.strip():
        song_bits.append(plats.strip()[:40])
    if song_bits:
        lines.append("🎵 Audio: " + " · ".join(song_bits))

    # Technical spec line: cuts, resolution/FPS, duration, loudness
    tech_bits: list[str] = []
    cuts = m.get("cuts")
    if isinstance(cuts, int) and cuts > 0:
        tech_bits.append(f"{cuts} cuts")
    w, h = m.get("width"), m.get("height")
    res = str(m.get("resolution") or "").strip()
    if not res and isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
        res = f"{w}×{h}"
    fps = m.get("fps")
    if res and isinstance(fps, (int, float)) and math.isfinite(fps) and fps > 0:
        tech_bits.append(f"{res} @ {int(round(fps))}fps")
    elif res:
        tech_bits.append(res)
    elif isinstance(fps, (int, float)) and math.isfinite(fps) and fps > 0:
        tech_bits.append(f"{int(round(fps))}fps")
    dur = m.get("duration")
    if isinstance(dur, (int, float)) and math.isfinite(dur) and dur > 0:
        tech_bits.append(f"{float(dur):.1f}s")
    lufs = m.get("lufs")
    if isinstance(lufs, (int, float)) and math.isfinite(lufs):
        tech_bits.append(f"{float(lufs):.1f} LUFS")
    if tech_bits:
        lines.append("⚙️ Specs: " + " · ".join(tech_bits))

    note = " ".join(str(m.get("note") or m.get("warning") or "").split())[:200]
    if note:
        lines.append(f"ℹ️ {note}")

    text = "\n".join(lines)
    if len(text) <= cap_limit:
        return text
    return text[: cap_limit - 1].rstrip() + "…"


def build_delivery_keyboard(
    oid: str,
    *,
    has_hq_link: bool = True,
    hq_size_mb: float | None = None,
    include_remixes: bool = True,
    include_ratings: bool = True,
    rated_stars: int | None = None,
) -> dict[str, Any]:
    """Build delivery inline keyboard preserving legacy ``link:/hq:/del:/again:`` callbacks
    and adding one-tap ``ux:remix:`` and ``ux:rate:`` rows."""
    clean_oid = str(oid or "").strip()
    rows: list[list[dict[str, str]]] = []

    row1: list[dict[str, str]] = []
    if has_hq_link:
        if isinstance(hq_size_mb, (int, float)) and math.isfinite(hq_size_mb) and hq_size_mb > 0:
            dl_label = f"⬇️ Download HQ ({hq_size_mb:.0f} MB)"
        else:
            dl_label = "⬇️ Download HQ"
        row1.append(_btn(dl_label, f"link:{clean_oid}"))
    row1.append(_btn("📁 Send HQ", f"hq:{clean_oid}"))
    rows.append(row1)

    rows.append([
        _btn("🔁 Another Version", f"again:{clean_oid}"),
        _btn("💡 Why", f"ux:why:{clean_oid}"),
        _btn("🗑 Delete", f"del:{clean_oid}"),
    ])

    if include_remixes:
        rows.append([
            _btn(REMIX_PRESETS["faster"]["label"], f"ux:remix:{clean_oid}:faster"),
            _btn(REMIX_PRESETS["cinematic"]["label"], f"ux:remix:{clean_oid}:cinematic"),
            _btn(REMIX_PRESETS["flip_format"]["label"], f"ux:remix:{clean_oid}:flip_format"),
        ])

    if include_ratings:
        rating_row = []
        for stars in (5, 4, 3, 2):
            mark = "✅ " if rated_stars == stars else ""
            rating_row.append(_btn(f"{mark}⭐{stars}", f"ux:rate:{clean_oid}:{stars}"))
        rows.append(rating_row)

    return {"inline_keyboard": rows}


def format_queue_panel(
    running: Mapping[str, Any] | None = None,
    queued: Sequence[Mapping[str, Any]] = (),
    pending_retries: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Format a clean visual status panel for running jobs, queued jobs, and preview retries."""
    lines: list[str] = ["📋 EditorAI Job Queue", ""]

    if running:
        jid = str(running.get("id") or running.get("job_id") or "active")[:14]
        subj = " ".join(str(running.get("subject") or running.get("title") or running.get("brief") or "Edit job").split())[:55]
        stage = " ".join(str(running.get("stage") or "running").split())[:60]
        pct = running.get("percent")
        pct_txt = f" ({int(round(float(pct)))}%)" if isinstance(pct, (int, float)) and math.isfinite(pct) else ""
        elapsed = _fmt_clock(running.get("elapsed_s", 0.0))
        lines.append(f"▶️ Running [#{jid}]")
        lines.append(f"   {subj} · {stage}{pct_txt} · ⏱ {elapsed}")
    else:
        lines.append("🟢 Idle — no job currently running")

    lines.append("")
    q_list = list(queued or ())
    if q_list:
        lines.append(f"⏳ Queued ({len(q_list)}):")
        for idx, job in enumerate(q_list[:8], start=1):
            jid = str(job.get("id") or job.get("job_id") or idx)[:14]
            subj = " ".join(str(job.get("subject") or job.get("title") or job.get("brief") or "Edit job").split())[:50]
            fmt = str(job.get("format") or "").strip()
            length = job.get("length")
            extra_parts = [p for p in (fmt, f"{int(length)}s" if isinstance(length, (int, float)) and length > 0 else "") if p]
            extra = f" ({', '.join(extra_parts)})" if extra_parts else ""
            lines.append(f"   {idx}. [#{jid}] {subj}{extra}")
        if len(q_list) > 8:
            lines.append(f"   … and {len(q_list) - 8} more")
    else:
        lines.append("⏳ Queued: none")

    retries = list(pending_retries or ())
    if retries:
        lines.append("")
        lines.append(f"📤 Pending preview retries ({len(retries)}):")
        for item in retries[:4]:
            oid = str(item.get("oid") or item.get("id") or "preview")[:14]
            label = " ".join(str(item.get("subject") or item.get("title") or item.get("reason") or "awaiting retry").split())[:50]
            lines.append(f"   • [#{oid}] {label}")
        if len(retries) > 4:
            lines.append(f"   … and {len(retries) - 4} more")

    return "\n".join(lines)


def build_queue_keyboard(
    running: Mapping[str, Any] | None = None,
    queued: Sequence[Mapping[str, Any]] = (),
    *,
    max_cancel_buttons: int = 6,
) -> dict[str, Any]:
    """Build inline keyboard for the queue panel with per-job Cancel buttons and Refresh/Menu."""
    rows: list[list[dict[str, str]]] = []
    cancel_btns: list[dict[str, str]] = []
    cap = max(0, int(max_cancel_buttons))

    if running and cap > 0:
        jid = str(running.get("id") or running.get("job_id") or "").strip()
        if jid:
            subj = " ".join(str(running.get("subject") or running.get("title") or jid).split())[:18]
            cancel_btns.append(_btn(f"❌ Cancel {subj}", f"ux:cancel:{jid}"))

    for job in queued or ():
        if len(cancel_btns) >= cap:
            break
        jid = str(job.get("id") or job.get("job_id") or "").strip()
        if jid:
            subj = " ".join(str(job.get("subject") or job.get("title") or jid).split())[:18]
            cancel_btns.append(_btn(f"❌ Cancel {subj}", f"ux:cancel:{jid}"))

    if cancel_btns:
        rows.extend(_chunk(cancel_btns, 2))

    rows.append([
        _btn("🔄 Refresh Queue", "ux:action:queue"),
        _btn("⚙️ Menu", "ux:nav:main"),
    ])
    return {"inline_keyboard": rows}


CHOICES = {"quality": ("quick", "fast", "director", "masterpiece"), "platforms": ("all","tiktok","youtube","instagram")}

def remix_settings(previous, action, rendered_format):
    """Persist only validated one-tap choices. Never edit the user's song or subject string."""
    result = {}
    if isinstance(previous, dict):
        for key, allowed in (("pace", ("fast","slow")), ("style", ("smooth",)), ("format", ("vertical","landscape"))):
            if previous.get(key) in allowed:
                result[key] = previous[key]
    if action.get("flip_format") is True:
        result["format"] = "landscape" if rendered_format=="vertical" else "vertical"
    if action.get("pace") in ("slow","fast"):
        result["pace"] = action["pace"]
        if action["pace"]=="fast": result.pop("style",None)
    if action.get("style") == "smooth":
        result["style"] = "smooth"
    return result


def apply_remix(options, requested):
    overrides=remix_settings(requested,{},None)
    for k in ("format", "pace"):
        if k in overrides:
            options[k]=overrides[k]
    if overrides.get("style") == "smooth":
        for key in ("style_profile","template","ref_style","dark_grade","aura_on","fx3d_on","flicker"):
            options.pop(key,None)
        options.update(intent="smooth",preset="cinematic",style_archetype="cinematic_emotional",
                       no_flash=True,no_glow=True,mode="montage",cinematic=True)
    return options


def explain_edit(result, sample_rate=48000):
    """A compact receipt generated from the winning render, without source paths or private prompts."""
    def readable(value):
        return " ".join(str(value).replace("_"," ").split())[:110]
    plan = result.get("creative_plan") or {}
    comp = result.get("competition") or {}
    metrics = comp.get("metrics") or {}
    sound = result.get("sound") or {}
    lines = ["Why this edit"]
    treatment=plan.get("treatment") or result.get("style_name")
    if treatment:
        parts = [readable(treatment).title()]
        if result.get("creative_category") and result["creative_category"]!="other":
            parts.append(readable(result["creative_category"]))
        if plan.get("approach"):
            parts.append(readable(plan["approach"])+" opening")
        lines.append(" · ".join(parts))
    signals = next((r.get("signals",{}) for r in plan.get("shortlist") or []
                    if isinstance(r,dict) and r.get("key")==treatment), {})
    labels = {"category":"subject category","song":"music","movement":"footage motion",
              "preset":"style choice","direction":"energy curve","rating":"your ratings",
              "reference":"reference edits","brief":"your brief","mood":"mood"}
    reasons=[label for k,label in labels.items() if isinstance(signals.get(k),(float,int)) and signals[k]>0]
    if reasons:
        lines.append("Matched "+", ".join(reasons[:5])+".")
    learned=plan.get("learned") or {}
    n=learned.get("measurements",0)
    if n:
        pace=learned.get("measured_shot_s")
        kind="category" if learned.get("scope")=="category" else "matching"
        lines.append(f"{n} {kind} video measurements"+(f" · {pace:.2f}s median shot" if pace else ""))
    creators=(learned.get("hint_counts") or {}).get(treatment,0)
    if creators:
        lines.append(f"{creators} creators used labels associated with this style.")
    if (result.get("research") or {}).get("platforms"):
        from . import social_sources
        lines.append(social_sources.status_line(result["research"]["platforms"]))
    audition=plan.get("audition") or {}
    if audition.get("status")=="compared":
        lines.append(f"Compared {len(audition['previews'])} rough cuts · {readable(audition['chosen'])}")
    if plan.get("audience_samples"):
        lines.append(f"Used results from {plan['audience_samples']} comparable edits.")
    if plan.get("brand_hold_s"):
        lines.append(f"Brand close held for {plan['brand_hold_s']:.1f}s.")
    if sound:
        item=readable(sound.get("title") or "Selected recording")
        start=(result.get("excerpt") or {}).get("start_sample")
        if type(start) is int:
            item+=f" from {start/sample_rate:.3f}s"
        lines.append(item)
        details = []
        if sound.get("auditions"):
            details.append(f"{len(sound['auditions'])} auditions")
        if sound.get("windows_compared"):
            details.append(f"{sound['windows_compared']} windows")
        stats = sound.get("research") or {}
        for k,label in (('repeats','repeated sections'),('references','timing references'),('markers','hook markers'),
                        ('replay_peaks','replay peaks'),('lyric_cues','lyric cues')):
            if stats.get(k):
                details.append(f"{stats[k]} {label}")
        if details:
            lines.append(" · ".join(details))
        if sound.get("section_reason") or sound.get("why"):
            lines.append(readable(sound.get("section_reason") or sound["why"]))
        if (metrics.get("soundtrack") or {}).get("verified") is True:
            lines.append("Verified the selected audio against the export.")
        elif result.get("degraded"):
            lines.append("Audio verification incomplete. Review the export.")
    if comp.get("trials"):
        lines.append(f"{comp['trials']} completed render(s) · selected version {comp.get('winner',0)+1}")
    if metrics.get("lufs") is not None and metrics.get("true_peak") is not None:
        lines.append(f"{metrics['lufs']:.1f} LUFS · {metrics['true_peak']:.1f} dBTP")
    return "\n".join(lines)[:1500]
