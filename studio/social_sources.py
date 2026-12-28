"""Multi-platform social discovery & style-intelligence extraction (TikTok, Instagram Reels, YouTube).

Clean, testable public metadata discovery using yt-dlp extractors (plus official
public oEmbed fallback for direct TikTok video URLs when non-auth errors occur).
Never bypasses CAPTCHAs or authentication walls. Browser cookies are ONLY passed
when the user explicitly sets ``EDITOR_SOCIAL_COOKIES_BROWSER``.
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import http.client
from pathlib import Path
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import quote_plus, urlencode, urlsplit

import numpy as np

from .acquisition import AUDIO_TAIL as _AUDIO_TAIL_RE

SUPPORTED_PLATFORMS: tuple[str, ...] = ("tiktok", "instagram", "youtube")
PLATFORM_ALIASES: dict[str, str] = {
    "yt": "youtube",
    "youtube": "youtube",
    "tt": "tiktok",
    "tiktok": "tiktok",
    "ig": "instagram",
    "insta": "instagram",
    "instagram": "instagram",
    "reels": "instagram",
}
SITE_CODES: dict[str, str] = {
    "youtube": "yt",
    "tiktok": "tiktok",
    "instagram": "instagram",
}

COOKIES_ENV_VAR = "EDITOR_SOCIAL_COOKIES_BROWSER"
ALLOWED_COOKIE_BROWSERS = frozenset((
    "chrome",
    "chromium",
    "edge",
    "firefox",
    "brave",
    "opera",
    "safari",
    "vivaldi",
    "whale",
))
_COOKIE_SPEC_RE = re.compile(r"^([a-z]{3,16})(?::([A-Za-z0-9._ -]{1,64}))?$")

YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
TIKTOK_ID_RE = re.compile(r"^[0-9]{8,30}$")
INSTAGRAM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,40}$")
_HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]{2,48})")
_HANDLE_RE = re.compile(r"^@?([A-Za-z0-9_.]{2,40})$")
_SONG_RE = re.compile(
    r"(?i)(?:song|music|sound|audio|track|🎵|🎶)\s*[:\-–]\s*([^\n#|]{3,80})"
)
_ORIGINAL_SOUND_RE = re.compile(
    r"(?i)\b(?:original sound|son original|originalton|som original|sonido original|audio original)\b"
)
_BLOCKED_OR_AUTH_RE = re.compile(
    r"(?i)(?:"
    r"captcha|verify you are human|confirm you(?:'|’)?re not a bot|not a bot|"
    r"login required|please log ?in|sign in to|must be logged in|authentication required|"
    r"challenge_required|checkpoint_required|rate[- ]?limit|too many requests|"
    r"http error 429|http error 403|http error 401|account is private|age[- ]?restricted"
    r")"
)
_EDIT_CUE_RE = re.compile(
    r"(?i)\b(?:edit|edits|velocity|phonk|aura|amv|twixtor|aftereffects|capcut|transitions|fyp|viral|reels)\b"
)
_RAW_CUE_RE = re.compile(
    r"(?i)\b(?:4k|raw|clips?|scenepack|twixtor|highlights?|interview|live|concert|freestyle|"
    r"rolling|walkaround|goals|skills|dunks|training|workout|behind the scenes|moments|footage)\b"
)
_LOW_VALUE_RAW_RE = re.compile(
    r"(?i)\b(?:lyrics?|lyric video|full album|1 hour|live stream|reaction|reacts?|sped ?up|slowed|nightcore)\b"
)

STYLE_HASHTAGS: dict[str, tuple[str, ...]] = {
    "velocity": ("velocityedit", "velocity", "speedramp"),
    "phonk": ("phonkedit", "phonk", "driftphonk"),
    "aura": ("auraedit", "aura", "coldedit"),
    "cinematic": ("cinematicedit", "aestheticedit", "filmedit"),
    "sports": ("sportsedit", "highlightsedit", "athleteedit"),
    "car": ("caredit", "supercaredit", "carreels"),
    "minimal": ("minimaledit", "cleanedit", "minimalistedit"),
    "anime": ("animeedit", "amvedit", "twixtoredit"),
    "rap": ("rapedit", "hiphopedit", "musicedit"),
    "drill": ("drilledit", "ukdrilledit", "rapedit"),
    "gym": ("gymedit", "fitnessedit", "bodybuildingedit"),
    "story": ("storyedit", "emotionaledit", "cinematicedit"),
}

STYLE_SHOT_PRIORS: dict[str, float] = {
    "velocity": 0.36,
    "phonk": 0.44,
    "sports": 0.62,
    "car": 0.68,
    "drill": 0.52,
    "rap": 0.72,
    "anime": 0.50,
    "gym": 0.65,
    "aura": 0.88,
    "cinematic": 1.35,
    "story": 1.55,
    "minimal": 1.60,
}

STYLE_RESTRAINT_PROFILES: dict[str, dict[str, Any]] = {
    "cinematic": {
        "profile": "clean_cut_cinematic",
        "clean_cut_ratio": 0.78,
        "transition_budget": "low",
        "fx_intensity": "subtle",
        "guidance": "Top performers rely on clean cuts (75-80%), intentional holds, and subtle film grade; reserve transitions for emotional or beat shifts.",
    },
    "story": {
        "profile": "clean_cut_cinematic",
        "clean_cut_ratio": 0.80,
        "transition_budget": "low",
        "fx_intensity": "subtle",
        "guidance": "Narrative top performers prioritize clean story cuts and breathing room over flashy FX.",
    },
    "minimal": {
        "profile": "minimal_restraint",
        "clean_cut_ratio": 0.85,
        "transition_budget": "low",
        "fx_intensity": "subtle",
        "guidance": "Minimal top performers use crisp cuts, wide breathing holds, and near-zero overlays or shakes.",
    },
    "aura": {
        "profile": "dark_aura",
        "clean_cut_ratio": 0.70,
        "transition_budget": "moderate",
        "fx_intensity": "controlled",
        "guidance": "Dark-aura top performers pair moody color contrast and deliberate slow-mo holds with restrained impact accents.",
    },
    "velocity": {
        "profile": "velocity_heavy",
        "clean_cut_ratio": 0.52,
        "transition_budget": "high",
        "fx_intensity": "punchy",
        "guidance": "Velocity top performers use rhythmic speed ramps and beat-locked transitions, but still anchor >50% of cuts cleanly to preserve visual clarity.",
    },
    "phonk": {
        "profile": "impact_phonk",
        "clean_cut_ratio": 0.56,
        "transition_budget": "moderate",
        "fx_intensity": "punchy",
        "guidance": "Phonk top performers hit hard on main drops with punch zooms/shakes while keeping setup shots sharp and uncluttered.",
    },
    "sports": {
        "profile": "balanced_dynamic",
        "clean_cut_ratio": 0.64,
        "transition_budget": "moderate",
        "fx_intensity": "controlled",
        "guidance": "Sports top performers let clean action motion read clearly, firing speed ramps and punch zooms only on peak goals/dunks/drops.",
    },
    "car": {
        "profile": "balanced_dynamic",
        "clean_cut_ratio": 0.62,
        "transition_budget": "moderate",
        "fx_intensity": "controlled",
        "guidance": "Automotive top performers combine smooth rolling holds with beat-motivated whip pans and rolling speed ramps.",
    },
    "rap": {
        "profile": "dark_aura",
        "clean_cut_ratio": 0.66,
        "transition_budget": "moderate",
        "fx_intensity": "controlled",
        "guidance": "Artist/rap top performers balance clean performance charisma shots with sharp beat-locked drop accents.",
    },
    "drill": {
        "profile": "impact_phonk",
        "clean_cut_ratio": 0.58,
        "transition_budget": "moderate",
        "fx_intensity": "punchy",
        "guidance": "Drill top performers pair gritty clean cuts with tight snare-locked punch accents.",
    },
    "anime": {
        "profile": "velocity_heavy",
        "clean_cut_ratio": 0.54,
        "transition_budget": "high",
        "fx_intensity": "punchy",
        "guidance": "Anime top performers use smooth twixtor velocity curves and motivated flow transitions on peaks.",
    },
    "gym": {
        "profile": "impact_phonk",
        "clean_cut_ratio": 0.62,
        "transition_budget": "moderate",
        "fx_intensity": "controlled",
        "guidance": "Fitness top performers contrast quiet build-up holds with hard drop cuts on heavy lifts.",
    },
}

CATEGORY_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "football": {
        "raw": ("goals skills", "match highlights", "training clips", "celebration"),
        "raw_tags": ("clips", "highlights", "skills", "twixtor"),
        "ref_tags": ("footballEdit", "footballedits", "socceredit"),
        "ref_terms": ("football edit", "velocity edit"),
    },
    "basketball": {
        "raw": ("dunks crossovers", "game highlights", "warm up clips"),
        "raw_tags": ("highlights", "dunks", "clips"),
        "ref_tags": ("basketballedit", "nbaedit", "hoopsedit"),
        "ref_terms": ("basketball edit", "nba edit"),
    },
    "sports": {
        "raw": ("highlights", "best moments", "training footage"),
        "raw_tags": ("highlights", "clips", "training"),
        "ref_tags": ("sportsedit", "athleteedit", "highlightsedit"),
        "ref_terms": ("sports edit", "highlights edit"),
    },
    "rap": {
        "raw": ("live performance", "concert 4k", "studio freestyle", "interview"),
        "raw_tags": ("live", "concert", "clips", "freestyle"),
        "ref_tags": ("rapedit", "hiphopedit", "rapedits"),
        "ref_terms": ("rap edit", "aura edit"),
    },
    "drill": {
        "raw": ("live performance", "freestyle session", "music video clips"),
        "raw_tags": ("live", "freestyle", "clips"),
        "ref_tags": ("drilledit", "rapedit", "phonkedit"),
        "ref_terms": ("drill edit", "rap edit"),
    },
    "performance": {
        "raw": ("live performance", "concert 4k", "behind the scenes"),
        "raw_tags": ("live", "concert", "clips"),
        "ref_tags": ("concertedit", "musicedit", "artistedit"),
        "ref_terms": ("performance edit", "cinematic edit"),
    },
    "car": {
        "raw": ("rolling shots 4k", "night drive", "walkaround details"),
        "raw_tags": ("rolling", "carspotting", "4k"),
        "ref_tags": ("caredit", "caredits", "phonkedit"),
        "ref_terms": ("car edit", "phonk edit"),
    },
    "cars": {
        "raw": ("rolling shots 4k", "night drive", "walkaround details"),
        "raw_tags": ("rolling", "carspotting", "4k"),
        "ref_tags": ("caredit", "caredits", "phonkedit"),
        "ref_terms": ("car edit", "phonk edit"),
    },
    "gym": {
        "raw": ("training 4k", "workout clips", "physique posing"),
        "raw_tags": ("training", "workout", "gymclips"),
        "ref_tags": ("gymedit", "fitnessedit", "phonkedit"),
        "ref_terms": ("gym edit", "motivation edit"),
    },
    "anime": {
        "raw": ("twixtor 4k", "raw clips", "scenepack"),
        "raw_tags": ("twixtor", "scenepack", "rawclips"),
        "ref_tags": ("animeedit", "amvedit", "velocityedit"),
        "ref_terms": ("anime edit", "amv edit"),
    },
    "cinema": {
        "raw": ("scenepack 4k", "best scenes", "behind the scenes"),
        "raw_tags": ("scenepack", "scenes", "clips"),
        "ref_tags": ("cinemaedit", "filmedit", "movieedit"),
        "ref_terms": ("cinematic edit", "film edit"),
    },
    "gaming": {
        "raw": ("gameplay highlights 4k", "best clips", "montage raw"),
        "raw_tags": ("clips", "highlights", "gameplay"),
        "ref_tags": ("gamingedit", "montageedit", "velocityedit"),
        "ref_terms": ("gaming edit", "montage edit"),
    },
    "fashion": {
        "raw": ("runway walk 4k", "editorial photoshoot", "behind the scenes"),
        "raw_tags": ("runway", "fashion", "clips"),
        "ref_tags": ("fashionedit", "aestheticedit", "auraedit"),
        "ref_terms": ("fashion edit", "aesthetic edit"),
    },
    "travel": {
        "raw": ("4k drone footage", "cinematic broll", "street walk"),
        "raw_tags": ("travel", "broll", "4k"),
        "ref_tags": ("traveledit", "cinematicedit", "aestheticedit"),
        "ref_terms": ("travel edit", "cinematic edit"),
    },
    "story": {
        "raw": ("interview", "documentary moments", "portrait footage"),
        "raw_tags": ("moments", "clips", "story"),
        "ref_tags": ("storyedit", "emotionaledit", "cinematicedit"),
        "ref_terms": ("story edit", "emotional edit"),
    },
    "other": {
        "raw": ("clips 4k", "best moments", "interview footage"),
        "raw_tags": ("clips", "moments", "4k"),
        "ref_tags": ("edits", "cinematicedit", "viral"),
        "ref_terms": ("edit", "cinematic edit"),
    },
}

# Normalized (left, top, right, bottom) UI overlay margins per vertical platform.
PLATFORM_UI_SAFE_MARGINS: dict[str, tuple[float, float, float, float]] = {
    "tiktok": (0.04, 0.10, 0.14, 0.18),
    "instagram": (0.04, 0.10, 0.12, 0.16),
    "youtube": (0.04, 0.08, 0.12, 0.15),
    "default": (0.04, 0.08, 0.10, 0.14),
}

_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def normalize_platform(platform: str | None) -> str:
    """Normalize a platform name or alias to 'tiktok', 'instagram', or 'youtube'."""
    key = str(platform or "").strip().casefold()
    if key in PLATFORM_ALIASES:
        return PLATFORM_ALIASES[key]
    raise ValueError(f"Unsupported social platform: {platform!r}")


def _words(text: str | None) -> list[str]:
    norm = unicodedata.normalize("NFKD", str(text or "").casefold())
    cleaned = "".join(c for c in norm if not unicodedata.combining(c))
    return re.findall(r"[^\W_]+", cleaned)


def _compact(text: str | None) -> str:
    return "".join(_words(text))


def slugify_tag(text: str | None, max_len: int = 48) -> str:
    """Convert free text into a clean ASCII alphanumeric hashtag slug."""
    norm = unicodedata.normalize("NFKD", str(text or "").casefold())
    ascii_only = "".join(c for c in norm if not unicodedata.combining(c))
    slug = re.sub(r"[^a-z0-9]+", "", ascii_only)
    return slug[:max_len]


def extract_hashtags(text: str | None) -> list[str]:
    """Extract unique lowercase hashtag names (without leading '#') from text."""
    out: list[str] = []
    seen: set[str] = set()
    for match in _HASHTAG_RE.finditer(str(text or "")):
        tag = match.group(1).casefold()
        if tag not in seen:
            seen.add(tag)
            out.append(tag)
    return out


_JUNK_AUDIO_HINT_RE = re.compile(
    r"(?i)(?:^\s*[,;]|,.*,|\b(?:review|walkaround|interior|exterior|mansory|supersuv|unboxing|"
    r"subscribe|channel|instagram|tiktok\.com|youtube\.com|http|www\.|compilation|episode|part \d|"
    r"audi [rsq]+\d|bmw m\d|mercedes amg|porsche \d|lamborghini|ferrari|4k|60fps|1080p|uhd)\b)"
)


def _valid_audio_hint(text: str | None) -> str | None:
    s = str(text or "").strip(" .,-–—|•")
    if not (3 <= len(s) <= 68):
        return None
    if sum(c.isalpha() for c in s) < 3 or s.count(",") >= 2 or "#" in s:
        return None
    if _ORIGINAL_SOUND_RE.search(s) or _JUNK_AUDIO_HINT_RE.search(s):
        return None
    return s


def extract_audio_hint(meta: Mapping[str, Any]) -> str | None:
    """Extract an optional song/audio label from social metadata, ignoring original sound & SEO tag spam."""
    if not isinstance(meta, Mapping):
        return None
    direct_song = _valid_audio_hint(str(meta.get("song") or ""))
    if direct_song:
        return direct_song
    track = str(meta.get("track") or "").strip()
    artist = str(meta.get("artist") or meta.get("music_author") or "").strip()
    if track and not _ORIGINAL_SOUND_RE.search(track):
        combined = f"{artist} - {track}" if artist and artist.casefold() not in track.casefold() else track
        valid = _valid_audio_hint(combined)
        if valid:
            return valid
    for field in ("description", "title"):
        raw = str(meta.get(field) or "")
        match = _SONG_RE.search(raw)
        if match:
            cand = _valid_audio_hint(match.group(1))
            if cand:
                return cand
    return None


def is_blocked_or_auth_error(text: str | bytes | None) -> bool:
    """Return True if stderr/response text indicates a CAPTCHA, auth wall, or rate limit."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return bool(_BLOCKED_OR_AUTH_RE.search(str(text or "")))


def cookies_from_browser_args(env: Mapping[str, str] | None = None) -> list[str]:
    """Return yt-dlp ``--cookies-from-browser`` args ONLY when explicitly enabled by user env var."""
    source = os.environ if env is None else env
    raw = str(source.get(COOKIES_ENV_VAR) or "").strip()
    if not raw:
        return []
    match = _COOKIE_SPEC_RE.fullmatch(raw)
    if not match:
        return []
    browser = match.group(1).casefold()
    if browser not in ALLOWED_COOKIE_BROWSERS:
        return []
    profile = match.group(2)
    spec = f"{browser}:{profile}" if profile else browser
    return ["--cookies-from-browser", spec]


def _default_ytdlp_prefix() -> list[str]:
    return [sys.executable, "-m", "yt_dlp", "--ignore-config", "--ignore-errors"]


def _deadline_expired(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= float(deadline)


def _remaining_timeout(timeout: float, deadline: float | None) -> float:
    base = max(1.0, float(timeout or 60.0))
    if deadline is None:
        return base
    rem = float(deadline) - time.monotonic()
    return max(0.0, min(base, rem))


def _infer_style_hints(brief: str | None, style_hint: str | None) -> list[str]:
    """Return ordered canonical style keys from explicit style_hint and brief cues."""
    found: list[str] = []

    def add(name: str) -> None:
        key = name.strip().casefold()
        if key in STYLE_HASHTAGS and key not in found:
            found.append(key)

    if isinstance(style_hint, str) and style_hint.strip():
        for token in re.split(r"[\s,/|]+", style_hint.strip()):
            add(token)

    visual_brief = _AUDIO_TAIL_RE.split(str(brief or ""), maxsplit=1)[0]
    lowered = visual_brief.casefold()
    for style_key in (
        "velocity",
        "phonk",
        "aura",
        "cinematic",
        "sports",
        "car",
        "minimal",
        "anime",
        "drill",
        "rap",
        "gym",
        "story",
    ):
        if re.search(rf"\b{re.escape(style_key)}(?:edit|edits)?\b", lowered):
            add(style_key)
    return found


def build_social_queries(
    subject: str,
    category: str = "other",
    brief: str = "",
    style_hint: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Generate targeted TikTok, Instagram Reels, and YouTube queries.

    Distinguishes raw footage queries (``purpose="raw"``) from reference-edit
    queries (``purpose="reference"``) such as ``#<subject>edit``, ``#velocityedit``,
    ``#phonkedit``, and ``#footballEdit``.
    """
    clean_subject = " ".join(str(subject or "").split())[:100]
    cat = str(category or "other").strip().casefold()
    if cat not in CATEGORY_TEMPLATES:
        cat = "other"
    tpl = CATEGORY_TEMPLATES[cat]
    styles = _infer_style_hints(brief, style_hint)

    if not clean_subject:
        return {"tiktok": [], "instagram": [], "youtube": [], "raw": [], "reference": []}

    slug = slugify_tag(clean_subject)
    handle = re.sub(r"[^A-Za-z0-9_.]", "", clean_subject.casefold().replace(" ", ""))[:30]

    tiktok: list[dict[str, Any]] = []
    instagram: list[dict[str, Any]] = []
    youtube: list[dict[str, Any]] = []

    def push(
        bucket: list[dict[str, Any]],
        platform: str,
        query: str,
        *,
        kind: str,
        purpose: str,
        role: str,
    ) -> None:
        q = " ".join(str(query or "").split())
        if not q:
            return
        bucket.append({
            "platform": platform,
            "query": q,
            "kind": kind,
            "purpose": purpose,
            "role": role,
        })

    # --- TikTok queries ---
    if slug:
        # Reference-edit hashtags first for style intelligence
        push(tiktok, "tiktok", f"#{slug}edit", kind="tag", purpose="reference", role="subject_edit")
        push(tiktok, "tiktok", f"#{slug}edits", kind="tag", purpose="reference", role="subject_edit")
        for st in styles[:2]:
            for tag in STYLE_HASHTAGS[st][:2]:
                push(tiktok, "tiktok", f"#{tag}", kind="tag", purpose="reference", role=f"style_{st}")
            push(tiktok, "tiktok", f"#{slug}{st}", kind="tag", purpose="reference", role=f"subject_style_{st}")
        for ref_tag in tpl["ref_tags"][:2]:
            push(tiktok, "tiktok", f"#{ref_tag}", kind="tag", purpose="reference", role="category_edit")
        # Raw footage hashtags & profile
        for raw_tag in tpl["raw_tags"][:2]:
            push(tiktok, "tiktok", f"#{slug}{raw_tag}", kind="tag", purpose="raw", role="subject_raw_tag")
        push(tiktok, "tiktok", f"#{slug}", kind="tag", purpose="raw", role="subject_tag")
        if handle and len(handle) >= 3:
            push(tiktok, "tiktok", f"@{handle}", kind="user", purpose="raw", role="subject_profile")

    # TikTok search phrases
    primary_style = styles[0] if styles else None
    if primary_style:
        push(tiktok, "tiktok", f"{clean_subject} {primary_style} edit", kind="search", purpose="reference", role="style_search")
    else:
        push(tiktok, "tiktok", f"{clean_subject} {tpl['ref_terms'][0]}", kind="search", purpose="reference", role="category_edit_search")
    push(tiktok, "tiktok", f"{clean_subject} {tpl['raw'][0]}", kind="search", purpose="raw", role="raw_search")

    # --- Instagram Reels queries ---
    if slug:
        push(instagram, "instagram", f"#{slug}edit", kind="tag", purpose="reference", role="subject_edit")
        push(instagram, "instagram", f"#{slug}reels", kind="tag", purpose="reference", role="subject_reels")
        for st in styles[:2]:
            push(instagram, "instagram", f"#{STYLE_HASHTAGS[st][0]}", kind="tag", purpose="reference", role=f"style_{st}")
        push(instagram, "instagram", f"#{tpl['ref_tags'][0]}", kind="tag", purpose="reference", role="category_edit")
        push(instagram, "instagram", f"#{slug}", kind="tag", purpose="raw", role="subject_tag")
        push(instagram, "instagram", f"#{slug}{tpl['raw_tags'][0]}", kind="tag", purpose="raw", role="subject_raw_tag")
        if handle and len(handle) >= 3:
            push(instagram, "instagram", f"@{handle}", kind="reels", purpose="raw", role="subject_profile_reels")

    # --- YouTube queries ---
    for raw_suffix in tpl["raw"][:3]:
        push(youtube, "youtube", f"{clean_subject} {raw_suffix}", kind="search", purpose="raw", role="raw_footage")
    push(youtube, "youtube", f"{clean_subject} 4k clips", kind="search", purpose="raw", role="raw_footage")
    if primary_style:
        push(youtube, "youtube", f"{clean_subject} {primary_style} edit shorts", kind="search", purpose="reference", role=f"style_{primary_style}")
    push(youtube, "youtube", f"{clean_subject} {tpl['ref_terms'][0]} shorts", kind="search", purpose="reference", role="subject_edit")

    # Deduplicate per platform preserving order
    def dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[tuple[str, str, str]] = set()
        out: list[dict[str, Any]] = []
        for row in rows:
            key = (row["kind"], row["query"].casefold(), row["purpose"])
            if key not in seen:
                seen.add(key)
                out.append(row)
        return out

    tiktok = dedupe(tiktok)
    instagram = dedupe(instagram)
    youtube = dedupe(youtube)
    combined = [*tiktok, *instagram, *youtube]
    return {
        "tiktok": tiktok,
        "instagram": instagram,
        "youtube": youtube,
        "raw": [q for q in combined if q["purpose"] == "raw"],
        "reference": [q for q in combined if q["purpose"] == "reference"],
    }


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = int(float(value))
        return max(0, num)
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = float(value)
        return num if math.isfinite(num) and num >= 0.0 else default
    except (TypeError, ValueError, OverflowError):
        return default


def _aspect_info(width: int, height: int, platform: str, url: str, title: str) -> tuple[str, bool]:
    if width > 0 and height > 0:
        ratio = width / float(height)
        if ratio <= 0.65:
            return "9:16", True
        if ratio <= 0.88:
            return "4:5", True
        if ratio <= 1.15:
            return "1:1", False
        return "16:9", False
    lower_url = url.casefold()
    if platform in ("tiktok", "instagram") or "/shorts/" in lower_url or "#shorts" in title.casefold():
        return "9:16", True
    return "unknown", False


def _canonical_platform_id_and_url(
    raw_entry: Mapping[str, Any],
    platform: str,
) -> tuple[str, str, str] | None:
    """Return ``(canonical_id, raw_id, canonical_url)`` or None if untrusted/invalid."""
    raw_id = str(raw_entry.get("raw_id") or raw_entry.get("id") or "").strip()
    raw_url = str(raw_entry.get("webpage_url") or raw_entry.get("url") or "").strip()

    # Strip known prefixes if already present
    for prefix in ("tiktok:", "tt:", "instagram:", "ig:", "youtube:", "yt:"):
        if raw_id.casefold().startswith(prefix):
            raw_id = raw_id[len(prefix):]
            break

    if platform == "youtube":
        if not YOUTUBE_ID_RE.fullmatch(raw_id):
            # Try extracting from URL
            m = re.search(r"(?:v=|/shorts/|youtu\.be/)([A-Za-z0-9_-]{11})", raw_url)
            if not m:
                return None
            raw_id = m.group(1)
        if "/shorts/" in raw_url.casefold():
            url = f"https://www.youtube.com/shorts/{raw_id}"
        else:
            url = f"https://www.youtube.com/watch?v={raw_id}"
        return raw_id, raw_id, url

    if platform == "tiktok":
        if not TIKTOK_ID_RE.fullmatch(raw_id):
            m = re.search(r"/video/([0-9]{8,30})", raw_url)
            if not m:
                return None
            raw_id = m.group(1)
        canonical_url = f"https://www.tiktok.com/video/{raw_id}"
        if raw_url:
            parts = urlsplit(raw_url)
            if parts.scheme == "https" and parts.hostname in ("www.tiktok.com", "tiktok.com", "m.tiktok.com"):
                m_user = re.search(r"^/(@[A-Za-z0-9_.]{1,40})/video/([0-9]{8,30})", parts.path)
                if m_user and m_user.group(2) == raw_id:
                    canonical_url = f"https://www.tiktok.com/{m_user.group(1)}/video/{raw_id}"
        else:
            handle = str(raw_entry.get("uploader_id") or raw_entry.get("creator") or "").strip().lstrip("@")
            if handle and re.fullmatch(r"[A-Za-z0-9_.]{2,40}", handle):
                canonical_url = f"https://www.tiktok.com/@{handle}/video/{raw_id}"
        return f"tiktok:{raw_id}", raw_id, canonical_url

    if platform == "instagram":
        if not INSTAGRAM_ID_RE.fullmatch(raw_id):
            m = re.search(r"/(?:reel|reels|p)/([A-Za-z0-9_-]{6,40})", raw_url)
            if not m:
                return None
            raw_id = m.group(1)
        canonical_url = f"https://www.instagram.com/reel/{raw_id}/"
        if raw_url:
            parts = urlsplit(raw_url)
            if parts.scheme == "https" and parts.hostname in ("www.instagram.com", "instagram.com"):
                m_ig = re.search(r"^/(reel|p)/([A-Za-z0-9_-]{6,40})", parts.path)
                if m_ig and m_ig.group(2) == raw_id:
                    canonical_url = f"https://www.instagram.com/{m_ig.group(1)}/{raw_id}/"
        return f"instagram:{raw_id}", raw_id, canonical_url

    return None


def _score_candidate(
    *,
    title: str,
    channel: str,
    hashtags: Sequence[str],
    platform: str,
    duration: float,
    views: int,
    width: int,
    height: int,
    is_vertical: bool,
    aspect_hint: str,
    purpose: str,
    subject: str,
    category: str,
    brief: str,
    target_vertical: bool,
) -> float:
    score = 0.0
    subject_words = _words(subject)
    subject_compact = _compact(subject)
    title_words = _words(title)
    title_compact = _compact(title)
    channel_compact = _compact(channel)
    tags_joined = " ".join(hashtags)

    subject_matched = False
    if subject_words:
        # Contiguous word match in title
        n = len(subject_words)
        if any(title_words[i:i + n] == subject_words for i in range(len(title_words) - n + 1)):
            score += 3.0
            subject_matched = True
        elif subject_compact and subject_compact in title_compact:
            score += 2.5
            subject_matched = True
        elif subject_compact and any(subject_compact in t for t in hashtags):
            score += 2.2
            subject_matched = True
        elif subject_compact and (subject_compact in channel_compact or channel_compact == subject_compact):
            score += 1.6
            subject_matched = True
        else:
            # Partial token overlap for multi-word subjects
            overlap = sum(1 for w in subject_words if len(w) >= 3 and w in title_words)
            if overlap:
                score += 0.8 * (overlap / len(subject_words))
                subject_matched = overlap >= max(1, len(subject_words) - 1)
    else:
        score += 1.0

    # Brief & category cue overlap
    brief_visual = _AUDIO_TAIL_RE.split(str(brief or ""), maxsplit=1)[0]
    brief_tokens = {w for w in _words(brief_visual) if len(w) >= 4} - set(subject_words)
    cat_key = str(category or "").casefold()
    if cat_key and cat_key != "other":
        brief_tokens.add(cat_key)
    if brief_tokens:
        haystack = set(title_words) | set(hashtags)
        matches = len(brief_tokens & haystack)
        score += min(1.5, matches * 0.5)

    # Purpose alignment
    combined_text = f"{title} {tags_joined}"
    if purpose == "reference":
        if _EDIT_CUE_RE.search(combined_text):
            score += 1.0
        if 5.0 <= duration <= 90.0:
            score += 0.5
        elif duration > 180.0:
            score -= 0.8
    else:
        if _RAW_CUE_RE.search(combined_text):
            score += 0.7
        if _LOW_VALUE_RAW_RE.search(title):
            score -= 1.5
        if 4.0 <= duration <= 600.0:
            score += 0.3

    # Vertical-native & resolution ranking
    max_dim = max(width, height)
    min_dim = min(width, height) if width > 0 and height > 0 else 0
    if target_vertical:
        if is_vertical:
            score += 1.8
            if platform in ("tiktok", "instagram"):
                score += 0.4
        elif aspect_hint == "16:9":
            score += 0.1
    else:
        if aspect_hint == "16:9":
            score += 1.2
        elif is_vertical:
            score += 0.2

    if min_dim >= 1080 or max_dim >= 1920:
        score += 1.0
    elif min_dim >= 720 or max_dim >= 1280:
        score += 0.55
    elif max_dim > 0 and max_dim < 480:
        score -= 0.5

    # Bounded engagement tie-breaker (never lets unrelated viral clips win)
    if views > 0:
        view_bonus = min(1.0, math.log10(max(1, views)) / 7.0)
        score += view_bonus if subject_matched else view_bonus * 0.2

    return round(max(0.0, score), 4)


def normalize_candidate(
    entry: Mapping[str, Any],
    *,
    platform: str,
    purpose: str = "raw",
    query: str = "",
    subject: str = "",
    category: str = "other",
    brief: str = "",
    target_vertical: bool = True,
) -> dict[str, Any] | None:
    """Normalize a raw yt-dlp/platform entry into a canonical multi-platform candidate dict."""
    if not isinstance(entry, Mapping):
        return None
    norm_plat = normalize_platform(platform)
    ident = _canonical_platform_id_and_url(entry, norm_plat)
    if ident is None:
        return None
    canon_id, raw_id, url = ident

    title = " ".join(str(entry.get("title") or entry.get("fulltitle") or entry.get("description") or "").split())[:240]
    handle = str(entry.get("uploader_id") or entry.get("channel_handle") or "").strip()
    if not handle:
        chan_url = str(entry.get("channel_url") or entry.get("uploader_url") or "")
        m_handle = re.search(r"/(@[A-Za-z0-9_.\-]+)", chan_url)
        if m_handle:
            handle = m_handle.group(1)
    channel = " ".join(
        str(entry.get("channel") or entry.get("uploader") or entry.get("creator") or handle.lstrip("@") or "").split()
    )[:120]

    duration = _safe_float(entry.get("duration"), 0.0)
    views = _safe_int(entry.get("view_count") if "view_count" in entry else entry.get("views"), 0)
    likes = _safe_int(entry.get("like_count") if "like_count" in entry else entry.get("likes"), 0)
    width = _safe_int(entry.get("width"), 0)
    height = _safe_int(entry.get("height"), 0)
    aspect_hint = str(entry.get("aspect_hint") or "").strip()
    if aspect_hint in ("9:16", "4:5", "1:1", "16:9"):
        is_vertical = bool(entry.get("is_vertical")) if "is_vertical" in entry else aspect_hint in ("9:16", "4:5")
    else:
        aspect_hint, is_vertical = _aspect_info(width, height, norm_plat, url, title)

    # Collect hashtags from title, description, and explicit tags list
    raw_tags = entry.get("tags") or entry.get("hashtags") or []
    hashtags: list[str] = []
    seen_tags: set[str] = set()
    for t in raw_tags if isinstance(raw_tags, (list, tuple)) else ():
        cleaned = str(t or "").strip().lstrip("#").casefold()
        if cleaned and re.fullmatch(r"[a-z0-9_]{2,48}", cleaned) and cleaned not in seen_tags:
            seen_tags.add(cleaned)
            hashtags.append(cleaned)
    for t in extract_hashtags(f"{title} {entry.get('description') or ''}"):
        if t not in seen_tags:
            seen_tags.add(t)
            hashtags.append(t)

    norm_purpose = "reference" if str(purpose or entry.get("purpose") or "raw").casefold() == "reference" else "raw"
    song = extract_audio_hint(entry)

    rel = _score_candidate(
        title=title,
        channel=channel,
        hashtags=hashtags,
        platform=norm_plat,
        duration=duration,
        views=views,
        width=width,
        height=height,
        is_vertical=is_vertical,
        aspect_hint=aspect_hint,
        purpose=norm_purpose,
        subject=subject,
        category=category,
        brief=brief,
        target_vertical=target_vertical,
    )

    return {
        "id": canon_id,
        "raw_id": raw_id,
        "platform": norm_plat,
        "site": SITE_CODES[norm_plat],
        "url": url,
        "title": title,
        "channel": channel,
        "channel_id": str(entry.get("channel_id") or entry.get("uploader_id") or ""),
        "duration": duration,
        "views": views,
        "likes": likes,
        "width": width,
        "height": height,
        "aspect_hint": aspect_hint,
        "is_vertical": is_vertical,
        "purpose": norm_purpose,
        "rel": rel,
        "hashtags": hashtags[:20],
        "song": song,
        "query": str(query or entry.get("query") or ""),
        "upload_date": entry.get("upload_date") or entry.get("uploaded") or None,
        "published_at": entry.get("published_at") or entry.get("observed_at") or None,
        "timestamp": entry.get("timestamp") if isinstance(entry.get("timestamp"), (int, float)) else None,
    }


def _parse_ytdlp_json(stdout: bytes | str) -> list[dict[str, Any]]:
    """Parse yt-dlp ``--flat-playlist -J`` single JSON object or JSON-lines output."""
    text = stdout.decode("utf-8", "replace") if isinstance(stdout, bytes) else str(stdout or "")
    text = text.strip()
    if not text:
        return []
    try:
        doc = json.loads(text)
        if isinstance(doc, dict):
            entries = doc.get("entries")
            if isinstance(entries, list):
                return [e for e in entries if isinstance(e, dict)]
            if doc.get("id") or doc.get("webpage_url") or doc.get("url"):
                return [doc]
        elif isinstance(doc, list):
            return [e for e in doc if isinstance(e, dict)]
        return []
    except ValueError:
        out: list[dict[str, Any]] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                if isinstance(obj.get("entries"), list):
                    out.extend(e for e in obj["entries"] if isinstance(e, dict))
                else:
                    out.append(obj)
        return out


def _run_ytdlp_flat(
    target: str,
    *,
    limit: int,
    ytdlp_prefix: Sequence[str] | None,
    timeout: float,
    deadline: float | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if _deadline_expired(deadline):
        return [], {"ok": False, "blocked": False, "error": "deadline_expired"}
    eff_timeout = _remaining_timeout(timeout, deadline)
    if eff_timeout <= 0.0:
        return [], {"ok": False, "blocked": False, "error": "deadline_expired"}

    prefix = list(ytdlp_prefix) if ytdlp_prefix is not None else _default_ytdlp_prefix()
    cookies = cookies_from_browser_args()
    cmd = [
        *[str(x) for x in prefix],
        *cookies,
        "--flat-playlist",
        "-J",
        "--playlist-end",
        str(max(1, int(limit))),
        str(target),
    ]
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "timeout": eff_timeout,
    }
    if os.name == "nt" and _NO_WIN:
        kwargs["creationflags"] = _NO_WIN

    try:
        proc = subprocess.run(cmd, **kwargs)
    except subprocess.TimeoutExpired:
        return [], {"ok": False, "blocked": False, "error": "timeout"}
    except (OSError, ValueError) as exc:
        return [], {"ok": False, "blocked": False, "error": str(exc)[:160]}

    stderr_txt = (proc.stderr or b"").decode("utf-8", "replace")
    blocked = is_blocked_or_auth_error(stderr_txt)
    entries = _parse_ytdlp_json(proc.stdout or b"")
    if blocked and not entries:
        return [], {"ok": False, "blocked": True, "error": "blocked_or_auth_required"}
    if proc.returncode != 0 and not entries:
        last_line = next((ln.strip() for ln in reversed(stderr_txt.splitlines()) if ln.strip()), "yt-dlp failed")
        return [], {"ok": False, "blocked": blocked, "error": last_line[:160]}
    return entries[: max(1, int(limit))], {"ok": True, "blocked": blocked, "error": None}


def _tiktok_oembed_fallback(url: str, *, timeout: float = 10.0, deadline: float | None = None) -> list[dict[str, Any]]:
    """Official public TikTok oEmbed lookup for direct video URLs only (never bypasses auth/CAPTCHA)."""
    parts = urlsplit(str(url or "").strip())
    if parts.scheme != "https" or parts.hostname not in ("www.tiktok.com", "tiktok.com"):
        return []
    m = re.search(r"/video/([0-9]{8,30})", parts.path)
    if not m or _deadline_expired(deadline):
        return []
    vid = m.group(1)
    eff_timeout = min(10.0, _remaining_timeout(timeout, deadline))
    if eff_timeout <= 0.0:
        return []
    try:
        with closing(http.client.HTTPSConnection("www.tiktok.com", timeout=eff_timeout)) as conn:
            conn.request(
                "GET",
                "/oembed?" + urlencode({"url": url}),
                headers={"Accept": "application/json", "User-Agent": "studio-social-discovery/1.0"},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                return []
            payload = resp.read(256 * 1024)
            doc = json.loads(payload.decode("utf-8", "replace"))
            if not isinstance(doc, dict):
                return []
            return [{
                "id": vid,
                "url": url,
                "title": doc.get("title") or "",
                "uploader": doc.get("author_name") or "",
                "uploader_url": doc.get("author_url") or "",
                "width": doc.get("width") or 0,
                "height": doc.get("height") or 0,
            }]
    except (OSError, ValueError, http.client.HTTPException):
        return []


def _tiktok_targets(query: str) -> list[str]:
    q = " ".join(str(query or "").split())
    if not q:
        return []
    if q.startswith("https://"):
        parts = urlsplit(q)
        if parts.hostname in ("www.tiktok.com", "tiktok.com", "m.tiktok.com"):
            return [q]
        return []
    if q.startswith("@"):
        m = _HANDLE_RE.fullmatch(q)
        return [f"https://www.tiktok.com/@{m.group(1)}"] if m else []
    if q.startswith("#"):
        slug = slugify_tag(q)
        return [f"https://www.tiktok.com/tag/{slug}"] if slug else []
    targets: list[str] = []
    slug = slugify_tag(q)
    if slug:
        targets.append(f"https://www.tiktok.com/tag/{slug}")
    targets.append(f"https://www.tiktok.com/search/video?q={quote_plus(q)}")
    return targets


def _instagram_targets(query: str) -> list[str]:
    q = " ".join(str(query or "").split())
    if not q:
        return []
    if q.startswith("https://"):
        parts = urlsplit(q)
        if parts.hostname in ("www.instagram.com", "instagram.com"):
            return [q]
        return []
    if q.startswith("@"):
        m = _HANDLE_RE.fullmatch(q)
        return [f"https://www.instagram.com/{m.group(1)}/reels/"] if m else []
    slug = slugify_tag(q)
    if not slug:
        return []
    return [f"https://www.instagram.com/explore/tags/{slug}/"]


def _search_tiktok_with_status(
    query: str,
    limit: int = 15,
    ytdlp_prefix: Sequence[str] | None = None,
    timeout: float = 60,
    deadline: float | None = None,
    *,
    purpose: str = "raw",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    targets = _tiktok_targets(query)
    if not targets:
        return [], {"ok": True, "blocked": False, "error": None}
    last_status: dict[str, Any] = {"ok": True, "blocked": False, "error": None}
    for target in targets:
        if _deadline_expired(deadline):
            return [], {"ok": False, "blocked": False, "error": "deadline_expired"}
        entries, status = _run_ytdlp_flat(
            target,
            limit=limit,
            ytdlp_prefix=ytdlp_prefix,
            timeout=timeout,
            deadline=deadline,
        )
        last_status = status
        if status.get("blocked"):
            return [], status
        if entries:
            normed = [
                c
                for e in entries
                if (c := normalize_candidate(e, platform="tiktok", purpose=purpose, query=query)) is not None
            ]
            if normed:
                return normed[: max(1, int(limit))], {"ok": True, "blocked": False, "error": None}
        # Official public oEmbed fallback ONLY for direct public video URLs on non-auth failure
        if target.startswith("https://") and "/video/" in target and not status.get("blocked"):
            oembed_entries = _tiktok_oembed_fallback(target, timeout=min(10.0, float(timeout or 10.0)), deadline=deadline)
            normed = [
                c
                for e in oembed_entries
                if (c := normalize_candidate(e, platform="tiktok", purpose=purpose, query=query)) is not None
            ]
            if normed:
                return normed[: max(1, int(limit))], {"ok": True, "blocked": False, "error": None}
    return [], last_status


def search_tiktok(
    query: str,
    limit: int = 15,
    ytdlp_prefix: Sequence[str] | None = None,
    timeout: float = 60,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    """Search TikTok via yt-dlp flat-playlist extractor (tag/search/user/video URLs).

    Gracefully returns ``[]`` on rate limits, auth walls, CAPTCHAs, timeouts, or
    empty results without ever attempting to bypass access controls.
    """
    items, _ = _search_tiktok_with_status(
        query,
        limit=limit,
        ytdlp_prefix=ytdlp_prefix,
        timeout=timeout,
        deadline=deadline,
    )
    return items


def _search_instagram_with_status(
    query: str,
    limit: int = 15,
    ytdlp_prefix: Sequence[str] | None = None,
    timeout: float = 60,
    deadline: float | None = None,
    *,
    purpose: str = "raw",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    targets = _instagram_targets(query)
    if not targets:
        return [], {"ok": True, "blocked": False, "error": None}
    last_status: dict[str, Any] = {"ok": True, "blocked": False, "error": None}
    for target in targets:
        if _deadline_expired(deadline):
            return [], {"ok": False, "blocked": False, "error": "deadline_expired"}
        entries, status = _run_ytdlp_flat(
            target,
            limit=limit,
            ytdlp_prefix=ytdlp_prefix,
            timeout=timeout,
            deadline=deadline,
        )
        last_status = status
        if status.get("blocked"):
            return [], status
        if entries:
            normed = [
                c
                for e in entries
                if (c := normalize_candidate(e, platform="instagram", purpose=purpose, query=query)) is not None
            ]
            if normed:
                return normed[: max(1, int(limit))], {"ok": True, "blocked": False, "error": None}
    return [], last_status


def search_instagram(
    query: str,
    limit: int = 15,
    ytdlp_prefix: Sequence[str] | None = None,
    timeout: float = 60,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    """Search Instagram Reels/hashtags/profiles via yt-dlp flat-playlist extractor.

    Gracefully returns ``[]`` on login walls, CAPTCHAs, rate limits, or timeouts.
    """
    items, _ = _search_instagram_with_status(
        query,
        limit=limit,
        ytdlp_prefix=ytdlp_prefix,
        timeout=timeout,
        deadline=deadline,
    )
    return items


def search_youtube(
    query: str,
    limit: int = 15,
    ytdlp_prefix: Sequence[str] | None = None,
    timeout: float = 60,
    deadline: float | None = None,
) -> list[dict[str, Any]]:
    """Search YouTube via yt-dlp ``ytsearch<limit>:`` flat-playlist extractor."""
    q = " ".join(str(query or "").split())
    if not q or _deadline_expired(deadline):
        return []
    lim = max(1, int(limit))
    entries, _ = _run_ytdlp_flat(
        f"ytsearch{lim}:{q}",
        limit=lim,
        ytdlp_prefix=ytdlp_prefix,
        timeout=timeout,
        deadline=deadline,
    )
    out: list[dict[str, Any]] = []
    for e in entries:
        c = normalize_candidate(e, platform="youtube", purpose="raw", query=q)
        if c is not None:
            out.append(c)
    return out[:lim]


def _repost_signature(candidate: Mapping[str, Any]) -> tuple[str, int] | None:
    """Compute a conservative cross-platform repost key for near-identical title+duration."""
    title = str(candidate.get("title") or "")
    stripped = _HASHTAG_RE.sub(" ", title)
    compact = _compact(stripped)
    dur = _safe_float(candidate.get("duration"), 0.0)
    if len(compact) < 16 or dur <= 0.0:
        return None
    # 2-second bucket avoids false positives while catching exact cross-posts
    return compact[:72], int(round(dur / 2.0))


def _candidate_rank_key(candidate: Mapping[str, Any], target_vertical: bool) -> tuple[Any, ...]:
    w = _safe_int(candidate.get("width"), 0)
    h = _safe_int(candidate.get("height"), 0)
    pixels = w * h
    vert_pref = bool(candidate.get("is_vertical")) if target_vertical else (candidate.get("aspect_hint") == "16:9")
    return (
        float(candidate.get("rel") or 0.0),
        vert_pref,
        pixels,
        _safe_int(candidate.get("views"), 0),
        str(candidate.get("id") or ""),
    )


def _deduplicate_candidates(
    candidates: Iterable[dict[str, Any]],
    *,
    target_vertical: bool = True,
) -> list[dict[str, Any]]:
    """Deduplicate by canonical ID, URL, and conservative cross-platform repost signature."""
    by_id: dict[str, dict[str, Any]] = {}
    by_url: dict[str, str] = {}

    for cand in candidates:
        cid = str(cand.get("id") or "")
        url = str(cand.get("url") or "").rstrip("/").casefold()
        if not cid:
            continue
        existing_id = cid if cid in by_id else by_url.get(url)
        if existing_id is None:
            by_id[cid] = dict(cand)
            if url:
                by_url[url] = cid
        else:
            incumbent = by_id[existing_id]
            if _candidate_rank_key(cand, target_vertical) > _candidate_rank_key(incumbent, target_vertical):
                merged = dict(cand)
                by_id[existing_id] = merged

    # Cross-platform repost deduplication
    ranked_first = sorted(by_id.values(), key=lambda c: _candidate_rank_key(c, target_vertical), reverse=True)
    kept: list[dict[str, Any]] = []
    seen_repost: dict[tuple[str, int], dict[str, Any]] = {}
    for cand in ranked_first:
        sig = _repost_signature(cand)
        if sig is not None and sig in seen_repost:
            winner = seen_repost[sig]
            if winner["platform"] != cand["platform"]:
                also = list(winner.get("also_on") or [])
                if cand["platform"] not in also:
                    also.append(cand["platform"])
                    winner["also_on"] = also
                continue
        if sig is not None:
            seen_repost[sig] = cand
        kept.append(cand)
    return kept


def _invoke_yt_search(
    yt_search_fn: Callable[..., Any],
    query: str,
    limit: int,
    deadline: float | None,
) -> list[dict[str, Any]]:
    """Call an injected YouTube search function supporting common signatures."""
    try:
        return list(yt_search_fn(query, limit, deadline=deadline) or [])
    except TypeError:
        pass
    try:
        return list(yt_search_fn(query, limit) or [])
    except TypeError:
        return list(yt_search_fn(query) or [])


def prioritize_platforms(
    subject: str = "",
    category: str = "other",
    brief: str = "",
    *,
    requested_platforms: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Return a logical platform search order for the subject/category/brief.

    Always keeps all available platforms in the pool (when not explicitly
    restricted to a subset) so fallback across TikTok, Instagram Reels, and
    YouTube stays active, while putting the highest-yield platform first:
      - Cars, luxury, fashion, fitness, travel -> Instagram, TikTok, YouTube
      - Movies/TV, documentaries, interviews, gaming/tech -> YouTube, TikTok, Instagram
      - Sports (football, basketball, combat) -> TikTok, YouTube, Instagram
      - Rappers, viral creators, anime, general short-form -> TikTok, YouTube, Instagram
    """
    all_default = ("tiktok", "youtube", "instagram")
    if requested_platforms is not None:
        norm_req: list[str] = []
        for p in requested_platforms:
            try:
                np_name = normalize_platform(p)
            except ValueError:
                continue
            if np_name not in norm_req:
                norm_req.append(np_name)
        if not norm_req:
            return ()
        if set(norm_req) != set(all_default):
            return tuple(norm_req)

    cat = str(category or "other").strip().casefold()
    brief = _AUDIO_TAIL_RE.split(str(brief or ""), maxsplit=1)[0]
    brief = re.sub(r"(?i)\b(?:song|music|sound|audio|nummer|liedje|muziek)\s*[:=].*$", "", brief).strip()
    brief = re.sub(r"\b(?:no|without|avoid|exclude|skip)\s+(?:any\s+)?(?:documentary|documentaries|interviews?|podcasts?)\b",
                   "", brief, flags=re.I)
    text = f"{subject} {brief} {cat}".casefold()

    # An explicit interview or documentary direction can require a longer source
    # even for topics with a strong visual showcase prior. Keep provider overrides.
    if re.search(r"\b(?:documentary|documentaries|interviews?|podcasts?)\b", brief, re.I):
        order = ["youtube", "tiktok", "instagram"]
    elif cat in ("car", "automotive", "luxury", "fashion", "model", "beauty", "travel", "gym", "fitness", "product", "architecture", "food") or re.search(
        r"\b(bmw|mercedes|porsche|ferrari|lamborghini|gt3|gtr|supra|supercar|car|drift|luxury|watch|timepiece|fashion|model|aesthetic|fitness|gym|travel|beauty|skincare|serum|perfume)\b",
        text,
    ):
        order = ["instagram", "tiktok", "youtube"]
    elif cat in ("film", "movie", "tv", "documentary", "history", "gaming", "tech", "technology", "podcast", "interview") or re.search(
        r"\b(movie|film|scene|series|show|trailer|documentary|interview|podcast|speech|historical|gameplay|gaming|esports|tech|technology|gadget|chip)\b",
        text,
    ):
        order = ["youtube", "tiktok", "instagram"]
    elif cat in ("football", "basketball", "combat", "sports") or re.search(
        r"\b(football|soccer|basketball|nba|ufc|mma|boxing|fight|goal|dunk|highlight|messi|ronaldo|lebron|kobe)\b",
        text,
    ):
        order = ["tiktok", "youtube", "instagram"]
    else:
        # Default fallback order: TikTok -> YouTube -> Instagram
        order = ["tiktok", "youtube", "instagram"]

    # Explicit platform hint in the brief bumps that platform to #1 while keeping all 3.
    if re.search(r"\b(instagram|ig|reels?)\b", brief.casefold()):
        order = ["instagram"] + [p for p in order if p != "instagram"]
    elif re.search(r"\b(youtube|yt)\b", brief.casefold()):
        order = ["youtube"] + [p for p in order if p != "youtube"]
    elif re.search(r"\b(tiktok|tt)\b", brief.casefold()):
        order = ["tiktok"] + [p for p in order if p != "tiktok"]
    return tuple(order)


def discover_multiplatform(
    subject: str,
    category: str = "other",
    brief: str = "",
    *,
    platforms: Sequence[str] = ("tiktok", "instagram", "youtube"),
    limit_per_platform: int = 12,
    ytdlp_prefix: Sequence[str] | None = None,
    yt_search_fn: Callable[..., Any] | None = None,
    deadline: float | None = None,
    style_hint: str | None = None,
    target_vertical: bool = True,
    tiktok_search_fn: Callable[..., Any] | None = None,
    instagram_search_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Query TikTok, Instagram Reels, and YouTube with graceful fallback and unified ranking.

    Returns a dictionary containing:
      - ``candidates``: deduplicated, ranked normalized candidate dicts
      - ``raw``: subset with ``purpose == "raw"``
      - ``reference``: subset with ``purpose == "reference"``
      - ``by_platform``: mapping ``platform -> list[dict]``
      - ``platform_status``: per-platform health/error/block telemetry
      - ``platform_priority``: ordered list of platforms searched
      - ``edit_dna``: extracted viral edit structure cues via ``extract_edit_dna``
      - ``queries``: query plan from ``build_social_queries``
    """
    norm_platforms = list(prioritize_platforms(subject, category, brief, requested_platforms=platforms))

    lim = max(1, int(limit_per_platform))
    queries = build_social_queries(subject, category, brief, style_hint=style_hint)

    collected: list[dict[str, Any]] = []
    platform_status: dict[str, dict[str, Any]] = {}

    for plat in norm_platforms:
        if _deadline_expired(deadline):
            platform_status[plat] = {"ok": False, "blocked": False, "error": "deadline_expired", "count": 0}
            continue

        plat_queries = queries.get(plat) or []
        # Balance reference + raw queries per platform (up to 4 queries per platform)
        ref_qs = [q for q in plat_queries if q["purpose"] == "reference"][:2]
        raw_qs = [q for q in plat_queries if q["purpose"] == "raw"][:2]
        selected_qs = [*ref_qs, *raw_qs]
        plat_items: list[dict[str, Any]] = []
        status_info: dict[str, Any] = {"ok": True, "blocked": False, "error": None, "count": 0}

        for qrow in selected_qs:
            if _deadline_expired(deadline) or len(plat_items) >= lim:
                break
            qtext = qrow["query"]
            qpurpose = qrow["purpose"]
            per_q_limit = max(3, min(lim, math.ceil(lim / max(1, len(selected_qs))) + 2))
            try:
                if plat == "tiktok":
                    if tiktok_search_fn is not None:
                        raw_rows = list(tiktok_search_fn(qtext, per_q_limit) or [])
                        q_status = {"ok": True, "blocked": False, "error": None}
                    else:
                        raw_rows, q_status = _search_tiktok_with_status(
                            qtext,
                            limit=per_q_limit,
                            ytdlp_prefix=ytdlp_prefix,
                            deadline=deadline,
                            purpose=qpurpose,
                        )
                elif plat == "instagram":
                    if instagram_search_fn is not None:
                        raw_rows = list(instagram_search_fn(qtext, per_q_limit) or [])
                        q_status = {"ok": True, "blocked": False, "error": None}
                    else:
                        raw_rows, q_status = _search_instagram_with_status(
                            qtext,
                            limit=per_q_limit,
                            ytdlp_prefix=ytdlp_prefix,
                            deadline=deadline,
                            purpose=qpurpose,
                        )
                else:
                    if yt_search_fn is not None:
                        raw_rows = _invoke_yt_search(yt_search_fn, qtext, per_q_limit, deadline)
                    else:
                        raw_rows = search_youtube(
                            qtext,
                            limit=per_q_limit,
                            ytdlp_prefix=ytdlp_prefix,
                            deadline=deadline,
                        )
                    q_status = {"ok": True, "blocked": False, "error": None}
            except Exception as exc:
                err_txt = str(exc)[:160]
                blocked = is_blocked_or_auth_error(err_txt)
                status_info = {"ok": False, "blocked": blocked, "error": err_txt, "count": len(plat_items)}
                if blocked:
                    break
                continue

            if q_status.get("blocked"):
                status_info = {
                    "ok": False,
                    "blocked": True,
                    "error": q_status.get("error") or "blocked_or_auth_required",
                    "count": len(plat_items),
                }
                break
            if not q_status.get("ok") and not raw_rows and not plat_items:
                status_info["error"] = q_status.get("error")

            for raw_entry in raw_rows:
                normed = normalize_candidate(
                    raw_entry,
                    platform=plat,
                    purpose=qpurpose,
                    query=qtext,
                    subject=subject,
                    category=category,
                    brief=brief,
                    target_vertical=target_vertical,
                )
                if normed is not None:
                    plat_items.append(normed)

        deduped_plat = _deduplicate_candidates(plat_items, target_vertical=target_vertical)[:lim]
        status_info["count"] = len(deduped_plat)
        if deduped_plat:
            status_info["ok"] = True
            status_info["error"] = None
        elif status_info.get("error"):
            status_info["ok"] = False
        platform_status[plat] = status_info
        collected.extend(deduped_plat)

    ranked = _deduplicate_candidates(collected, target_vertical=target_vertical)
    ranked.sort(key=lambda c: _candidate_rank_key(c, target_vertical), reverse=True)

    by_platform: dict[str, list[dict[str, Any]]] = {p: [] for p in norm_platforms}
    for cand in ranked:
        by_platform.setdefault(cand["platform"], []).append(cand)

    raw_list = [c for c in ranked if c["purpose"] == "raw"]
    ref_list = [c for c in ranked if c["purpose"] == "reference"]
    dna_source = ref_list if ref_list else ranked
    edit_dna = extract_edit_dna(dna_source)

    return {
        "candidates": ranked,
        "raw": raw_list,
        "reference": ref_list,
        "by_platform": by_platform,
        "platform_status": platform_status,
        "edit_dna": edit_dna,
        "queries": queries,
    }


def _row_tags(row: Mapping[str, Any]) -> list[str]:
    tags: list[str] = []
    seen: set[str] = set()
    raw_tags = row.get("hashtags") or row.get("tags") or []
    if isinstance(raw_tags, (list, tuple)):
        for t in raw_tags:
            cleaned = str(t or "").strip().lstrip("#").casefold()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                tags.append(cleaned)
    for t in extract_hashtags(f"{row.get('title') or ''} {row.get('description') or ''}"):
        if t not in seen:
            seen.add(t)
            tags.append(t)
    return tags


def _row_styles(row: Mapping[str, Any], tags: Sequence[str] | None = None) -> list[str]:
    tag_list = list(tags) if tags is not None else _row_tags(row)
    text_blob = f"{row.get('title') or ''} {' '.join(tag_list)} {row.get('style') or ''}".casefold()
    matched: list[str] = []
    for style_name, style_tags in STYLE_HASHTAGS.items():
        if re.search(rf"\b{re.escape(style_name)}(?:edit|edits)?\b", text_blob) or any(
            st in tag_item for st in style_tags for tag_item in tag_list
        ):
            matched.append(style_name)
    return matched


def _parse_recency_score(row: Mapping[str, Any], now_ts: float) -> float:
    """Return a [0.0, 1.0] recency score from timestamp/upload_date/ISO date (0.5 if unknown)."""
    ts: float | None = None
    raw_ts = row.get("timestamp")
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) and math.isfinite(raw_ts) and raw_ts > 0:
        ts = float(raw_ts)
    if ts is None:
        up = str(row.get("upload_date") or row.get("uploaded") or "").strip()
        if re.fullmatch(r"\d{8}", up):
            try:
                ts = datetime(int(up[:4]), int(up[4:6]), int(up[6:8]), tzinfo=timezone.utc).timestamp()
            except ValueError:
                ts = None
    if ts is None:
        for field in ("published_at", "observed_at"):
            iso = str(row.get(field) or "").strip()
            if iso:
                try:
                    parsed = datetime.fromisoformat(iso.replace("Z", "+00:00"))
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=timezone.utc)
                    ts = parsed.timestamp()
                    break
                except ValueError:
                    continue
    if ts is None:
        return 0.5
    age_days = max(0.0, (now_ts - ts) / 86400.0)
    # Exponential half-life of ~180 days: fresh edits score near 1.0, older evergreen edits ~0.2-0.5
    return round(max(0.1, min(1.0, math.exp(-age_days / 260.0))), 4)


def _performance_metrics(row: Mapping[str, Any], now_ts: float) -> dict[str, Any]:
    views = _safe_int(row.get("views") if "views" in row else row.get("view_count"), 0)
    likes = _safe_int(row.get("likes") if "likes" in row else row.get("like_count"), 0)
    # Cap engagement ratio at 0.50 and scale confidence by view sample size so 2 likes / 3 views cannot outrank real hits
    raw_eng = (likes / float(views)) if views > 0 and likes > 0 else 0.0
    engagement_rate = round(min(0.50, max(0.0, raw_eng)), 4)
    view_confidence = min(1.0, views / 1000.0) if views > 0 else 0.0

    # Log-scaled reach + likes + engagement + recency + relevance hint
    view_score = min(1.0, math.log10(1 + views) / 7.0) if views > 0 else 0.0
    like_score = min(1.0, math.log10(1 + likes) / 6.0) if likes > 0 else 0.0
    eng_score = min(1.0, engagement_rate / 0.12) * view_confidence
    recency = _parse_recency_score(row, now_ts)
    rel_norm = min(1.0, max(0.0, _safe_float(row.get("rel"), 0.0) / 8.0))

    # Weighted performance score in [0.05, 1.0] (never zero for valid reference rows)
    perf = (
        0.46 * view_score
        + 0.20 * like_score
        + 0.16 * eng_score
        + 0.10 * recency
        + 0.08 * rel_norm
    )
    perf = round(max(0.05, min(1.0, perf)), 4)
    return {
        "views": views,
        "likes": likes,
        "engagement_rate": engagement_rate,
        "recency_score": recency,
        "performance_score": perf,
    }


def _extract_item_list(candidates_or_metrics: Any) -> list[Mapping[str, Any]]:
    if isinstance(candidates_or_metrics, Mapping):
        return list(candidates_or_metrics.get("reference") or candidates_or_metrics.get("candidates") or [])
    if isinstance(candidates_or_metrics, Iterable) and not isinstance(candidates_or_metrics, (str, bytes)):
        return [x for x in candidates_or_metrics if isinstance(x, Mapping)]
    return []


def rank_top_performing_references(
    candidates: Any,
    limit: int = 10,
    *,
    prefer_diversity: bool = True,
    now_ts: float | None = None,
) -> list[dict[str, Any]]:
    """Rank discovered reference edits by real performance signals and platform diversity.

    Scores candidates using log-scaled views, likes, view-calibrated engagement rate,
    recency, and relevance. When ``prefer_diversity=True``, ensures strong performers
    from TikTok, Instagram Reels, and YouTube are represented rather than letting a
    single platform crowd out all slots.
    """
    items = _extract_item_list(candidates)
    lim = max(0, int(limit))
    if not items or lim == 0:
        return []

    now = float(now_ts) if now_ts is not None else time.time()
    scored: list[dict[str, Any]] = []
    for row in items:
        plat = str(row.get("platform") or row.get("site") or "unknown").casefold()
        if plat in PLATFORM_ALIASES:
            plat = PLATFORM_ALIASES[plat]
        tags = _row_tags(row)
        styles = _row_styles(row, tags)
        dur = _safe_float(row.get("duration") if "duration" in row else row.get("dur"), 0.0)
        is_vert = (
            bool(row["is_vertical"])
            if "is_vertical" in row
            else (
                _safe_float(row.get("aspect"), 1.0) < 0.9
                if "aspect" in row and _safe_float(row.get("aspect"), 0.0) > 0.0
                else plat in ("tiktok", "instagram")
            )
        )
        aspect_hint = str(row.get("aspect_hint") or ("9:16" if is_vert else "16:9"))
        audio = extract_audio_hint(row)
        metrics = _performance_metrics(row, now)
        inferred_style = styles[0] if styles else (
            "velocity" if (0 < dur <= 22.0 and is_vert) else "cinematic"
        )
        scored.append({
            "id": str(row.get("id") or ""),
            "platform": plat,
            "url": str(row.get("url") or ""),
            "title": str(row.get("title") or ""),
            "channel": str(row.get("channel") or row.get("uploader") or ""),
            "duration": dur,
            "views": metrics["views"],
            "likes": metrics["likes"],
            "engagement_rate": metrics["engagement_rate"],
            "recency_score": metrics["recency_score"],
            "performance_score": metrics["performance_score"],
            "hashtags": tags[:12],
            "audio": audio,
            "song": audio,
            "inferred_style": inferred_style,
            "detected_styles": styles,
            "is_vertical": is_vert,
            "aspect_hint": aspect_hint,
        })

    scored.sort(
        key=lambda r: (r["performance_score"], r["views"], r["likes"], r["id"]),
        reverse=True,
    )

    if not prefer_diversity or len(scored) <= 1:
        return scored[:lim]

    # Group by platform while preserving performance order within each platform
    by_plat: dict[str, list[dict[str, Any]]] = {}
    for entry in scored:
        by_plat.setdefault(entry["platform"], []).append(entry)

    if len(by_plat) <= 1:
        return scored[:lim]

    # Seed top performer overall first, then interleave strongest remaining performers
    # across platforms so top-N reflects multi-platform winners without hiding the #1 hit.
    plat_order = sorted(
        by_plat.keys(),
        key=lambda p: (by_plat[p][0]["performance_score"], by_plat[p][0]["views"]),
        reverse=True,
    )
    picked: list[dict[str, Any]] = []
    cursors = {p: 0 for p in plat_order}
    # First pass: take top leader from each platform that has meaningful score (>= 35% of #1)
    top_score = scored[0]["performance_score"]
    for p in plat_order:
        if len(picked) >= lim:
            break
        first = by_plat[p][0]
        if first["performance_score"] >= top_score * 0.35 or p == plat_order[0]:
            picked.append(first)
            cursors[p] = 1

    # Remaining slots: purely by performance_score across all platforms
    remaining = [
        entry
        for p in plat_order
        for entry in by_plat[p][cursors[p]:]
    ]
    remaining.sort(
        key=lambda r: (r["performance_score"], r["views"], r["likes"], r["id"]),
        reverse=True,
    )
    picked.extend(remaining[: max(0, lim - len(picked))])
    picked.sort(
        key=lambda r: (r["performance_score"], r["views"], r["likes"], r["id"]),
        reverse=True,
    )
    return picked[:lim]


def extract_edit_dna(
    candidates_or_metrics: Any,
    *,
    top_limit: int = 10,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Summarize real viral TikTok/Instagram/YouTube edit structure cues and Top-Performer Style Fingerprint.

    Accepts either:
      - a list/iterable of normalized candidate dicts or measured metric dicts, or
      - the result dict returned by ``discover_multiplatform``.
    """
    items = _extract_item_list(candidates_or_metrics)

    if not items:
        default_restraint = dict(STYLE_RESTRAINT_PROFILES["cinematic"], avoid_over_effecting=True)
        return {
            "sample_count": 0,
            "platforms": {},
            "median_duration": None,
            "median_shot_length": 0.85,
            "shot_length_source": "default",
            "pace_tier": "medium",
            "vertical_ratio": 1.0,
            "dominant_aspect": "9:16",
            "common_hashtags": [],
            "detected_styles": [],
            "recommended_style": "cinematic",
            "dominant_style": "cinematic",
            "style_distribution": {},
            "top_performers": [],
            "restraint_cues": default_restraint,
            "structure_cues": {
                "typical_duration": None,
                "vertical_ratio": 1.0,
                "pace_tier": "medium",
                "estimated_shot_length": 0.85,
                "hook_window_s": 2.0,
                "drop_cues": ["clean_cut_arc", "intentional_hold"],
                "common_audio_trends": [],
                "platform_mix": {},
            },
            "audio_hints": [],
            "median_views": None,
            "confidence": 0.0,
        }

    now = float(now_ts) if now_ts is not None else time.time()
    top_performers = rank_top_performing_references(items, limit=top_limit, now_ts=now)

    platform_counts: Counter[str] = Counter()
    durations: list[float] = []
    weighted_durations: list[tuple[float, float]] = []
    measured_shots: list[float] = []
    views_list: list[int] = []
    aspect_counts: Counter[str] = Counter()
    vertical_flags: list[bool] = []
    tag_weights: Counter[str] = Counter()
    style_weights: Counter[str] = Counter()
    audio_weights: Counter[str] = Counter()
    audio_canonical: dict[str, str] = {}

    for row in items:
        plat = str(row.get("platform") or row.get("site") or "unknown").casefold()
        if plat in PLATFORM_ALIASES:
            plat = PLATFORM_ALIASES[plat]
        platform_counts[plat] += 1

        perf_info = _performance_metrics(row, now)
        # Performance weight emphasizes real top-performing edits (quadratic boost on score)
        weight = max(0.05, perf_info["performance_score"] ** 2)

        dur = _safe_float(row.get("duration") if "duration" in row else row.get("dur"), 0.0)
        if 1.0 <= dur <= 600.0:
            durations.append(dur)
            weighted_durations.append((dur, weight))

        # Check measured shot-length metrics (from references / analyzer)
        shot_val = None
        for key in ("shot_main", "shot", "median_shot_length"):
            val = _safe_float(row.get(key), 0.0)
            if 0.08 <= val <= 15.0:
                shot_val = val
                break
        if shot_val is None:
            cut_density = _safe_float(row.get("cut_density"), 0.0)
            if cut_density > 0.05:
                shot_val = min(15.0, max(0.08, 1.0 / cut_density))
        if shot_val is not None:
            measured_shots.append(shot_val)

        v = perf_info["views"]
        if v > 0:
            views_list.append(v)

        # Aspect & verticality
        if "is_vertical" in row:
            is_vert = bool(row["is_vertical"])
            vertical_flags.append(is_vert)
            ah = str(row.get("aspect_hint") or ("9:16" if is_vert else "16:9"))
            if ah != "unknown":
                aspect_counts[ah] += 1
        elif "aspect" in row and _safe_float(row.get("aspect"), 0.0) > 0.0:
            ratio = _safe_float(row.get("aspect"), 1.0)
            is_vert = ratio < 0.9
            vertical_flags.append(is_vert)
            aspect_counts["9:16" if ratio <= 0.65 else ("4:5" if ratio < 0.9 else ("1:1" if ratio <= 1.15 else "16:9"))] += 1
        elif plat in ("tiktok", "instagram"):
            vertical_flags.append(True)
            aspect_counts["9:16"] += 1

        # Hashtags & performance-weighted style votes
        tags = _row_tags(row)
        for tag in tags:
            tag_weights[tag] += weight

        row_styles = _row_styles(row, tags)
        if row_styles:
            share = weight / float(len(row_styles))
            for style_name in row_styles:
                style_weights[style_name] += share

        # Performance-weighted audio hints
        hint = extract_audio_hint(row)
        if hint:
            key = hint.casefold()
            audio_weights[key] += weight
            audio_canonical.setdefault(key, hint)

    median_dur = round(statistics.median(durations), 2) if durations else None
    weighted_dur = (
        round(sum(d * w for d, w in weighted_durations) / sum(w for _, w in weighted_durations), 2)
        if weighted_durations
        else None
    )
    median_views = int(round(statistics.median(views_list))) if views_list else None
    vertical_ratio = round(sum(1 for f in vertical_flags if f) / len(vertical_flags), 3) if vertical_flags else 1.0
    dominant_aspect = aspect_counts.most_common(1)[0][0] if aspect_counts else ("9:16" if vertical_ratio >= 0.5 else "16:9")

    # Performance-weighted style distribution
    total_style_w = sum(style_weights.values())
    if total_style_w > 0:
        ordered_styles = style_weights.most_common(6)
        style_distribution = {
            name: round(val / total_style_w, 4) for name, val in ordered_styles
        }
        detected_styles = [name for name, _ in ordered_styles]
        dominant_style = detected_styles[0]
    else:
        dominant_style = "velocity" if (median_dur and median_dur <= 22.0 and vertical_ratio >= 0.7) else "cinematic"
        style_distribution = {dominant_style: 1.0}
        detected_styles = []
    recommended_style = dominant_style

    if measured_shots:
        median_shot = round(float(statistics.median(measured_shots)), 3)
        shot_source = "measured"
    else:
        # Performance-weighted style shot prior
        if total_style_w > 0:
            base_shot = sum(
                STYLE_SHOT_PRIORS.get(s, 0.85) * w for s, w in style_weights.items()
            ) / total_style_w
        else:
            base_shot = STYLE_SHOT_PRIORS.get(dominant_style, 0.85)
        ref_dur = weighted_dur if weighted_dur is not None else median_dur
        if ref_dur is not None:
            if ref_dur <= 18.0:
                base_shot *= 0.88
            elif ref_dur >= 45.0:
                base_shot *= 1.15
        median_shot = round(max(0.25, min(2.5, base_shot)), 3)
        shot_source = "heuristic"

    if median_shot <= 0.42:
        pace_tier = "insane"
    elif median_shot <= 0.75:
        pace_tier = "fast"
    elif median_shot <= 1.45:
        pace_tier = "medium"
    else:
        pace_tier = "slow"

    # Restraint cues derived from the performance-dominant style
    restraint_template = STYLE_RESTRAINT_PROFILES.get(
        dominant_style, STYLE_RESTRAINT_PROFILES["cinematic"]
    )
    restraint_cues = dict(
        restraint_template,
        avoid_over_effecting=True,
    )

    # Structure cues for the AI Director
    hook_window_s = round(1.5 if pace_tier in ("insane", "fast") else (2.2 if pace_tier == "medium" else 3.0), 2)
    drop_cues: list[str] = []
    if dominant_style in ("velocity", "anime"):
        drop_cues = ["beat_drop_cascade", "velocity_ramp_accent", "clean_anchor_cuts"]
    elif dominant_style in ("phonk", "drill", "gym"):
        drop_cues = ["quiet_build_riser", "hard_drop_punch", "clean_setup_cuts"]
    elif dominant_style in ("aura", "rap"):
        drop_cues = ["atmospheric_intro_hold", "drop_contrast_shift", "restrained_accents"]
    elif dominant_style in ("sports", "car"):
        drop_cues = ["action_peak_hook", "beat_synced_highlights", "clean_motion_reads"]
    else:
        drop_cues = ["emotional_intro_hold", "clean_cut_arc", "gentle_outro_resolve"]

    audio_hints = [audio_canonical[k] for k, _ in audio_weights.most_common(8)]
    common_hashtags = [t for t, _ in tag_weights.most_common(12)]

    # Confidence grows with sample size, measured metrics, and performance telemetry
    sample_factor = min(1.0, len(items) / 8.0)
    has_views = bool(views_list)
    confidence = round(
        sample_factor * (0.95 if shot_source == "measured" else (0.78 if has_views else 0.65)),
        3,
    )

    structure_cues = {
        "typical_duration": weighted_dur if weighted_dur is not None else median_dur,
        "vertical_ratio": vertical_ratio,
        "pace_tier": pace_tier,
        "estimated_shot_length": median_shot,
        "hook_window_s": hook_window_s,
        "drop_cues": drop_cues,
        "common_audio_trends": audio_hints[:5],
        "platform_mix": dict(platform_counts),
    }

    return {
        "sample_count": len(items),
        "platforms": dict(platform_counts),
        "median_duration": median_dur,
        "median_shot_length": median_shot,
        "shot_length_source": shot_source,
        "pace_tier": pace_tier,
        "vertical_ratio": vertical_ratio,
        "dominant_aspect": dominant_aspect,
        "common_hashtags": common_hashtags,
        "detected_styles": detected_styles,
        "recommended_style": recommended_style,
        "dominant_style": dominant_style,
        "style_distribution": style_distribution,
        "top_performers": top_performers,
        "restraint_cues": restraint_cues,
        "structure_cues": structure_cues,
        "audio_hints": audio_hints,
        "median_views": median_views,
        "confidence": confidence,
    }


def _to_luma(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    arr = np.asarray(frame)
    if arr.ndim not in (2, 3) or arr.shape[0] < 4 or arr.shape[1] < 4:
        raise ValueError("Expected a 2D or 3D image frame with dimensions >= 4x4")
    if arr.ndim == 3 and arr.shape[2] < 3:
        raise ValueError("Expected at least 3 color channels for 3D image frame")

    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if float(np.nanmax(arr)) <= 1.05 else 1.0
        f = np.clip(np.nan_to_num(arr.astype(np.float32) * scale), 0.0, 255.0)
    else:
        f = arr.astype(np.float32)

    if f.ndim == 2:
        return f, None
    rgb = f[:, :, :3]
    # Works identically for BGR or RGB within tolerance (equal-ish green dominance)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return luma, rgb


def _is_bar_line(line: np.ndarray, bar_threshold: float) -> bool:
    mean_v = float(line.mean())
    std_v = float(line.std())
    if mean_v <= bar_threshold and std_v <= 8.0 and float(np.percentile(line, 95)) <= bar_threshold + 12.0:
        return True
    if mean_v >= 242.0 and std_v <= 6.0 and float(np.percentile(line, 5)) >= 232.0:
        return True
    return False


def _detect_corner_watermark(
    luma_patch: np.ndarray,
    inner_patch: np.ndarray,
    rgb_patch: np.ndarray | None,
) -> bool:
    """Detect localized high-contrast TikTok/IG watermark text/logo in a corner region."""
    if luma_patch.size < 32 or inner_patch.size < 32:
        return False

    bright_frac = float((luma_patch >= 195.0).mean())
    if not (0.01 <= bright_frac <= 0.42):
        return False

    # Spatial gradient strength (text/logo strokes create sharp local edges)
    grad_patch = float(
        np.abs(np.diff(luma_patch, axis=1)).mean() + np.abs(np.diff(luma_patch, axis=0)).mean()
    )
    grad_inner = float(
        np.abs(np.diff(inner_patch, axis=1)).mean() + np.abs(np.diff(inner_patch, axis=0)).mean()
    )
    patch_std = float(luma_patch.std())
    inner_std = float(inner_patch.std())

    # Strong localized edge contrast vs calmer adjacent interior
    if grad_patch >= max(6.5, grad_inner * 1.85 + 4.0) and patch_std >= max(18.0, inner_std * 1.5 + 8.0):
        return True

    # TikTok cyan/magenta chromatic watermark signature next to bright text
    if rgb_patch is not None and rgb_patch.size >= 96:
        c0 = rgb_patch[:, :, 0]
        c1 = rgb_patch[:, :, 1]
        c2 = rgb_patch[:, :, 2]
        chroma = np.maximum(np.maximum(c0, c1), c2) - np.minimum(np.minimum(c0, c1), c2)
        sat_bright_frac = float(((chroma >= 70.0) & (luma_patch >= 140.0)).mean())
        if sat_bright_frac >= 0.008 and grad_patch >= max(5.0, grad_inner * 1.6 + 3.0):
            return True

    return False


def detect_platform_crop_box(
    frame: np.ndarray,
    *,
    platform: str | None = None,
    remove_bars: bool = True,
    remove_watermark: bool = True,
    apply_ui_safe_margin: bool = False,
    bar_threshold: int = 16,
    min_keep_ratio: float = 0.25,
) -> dict[str, Any]:
    """Detect letterbox/pillarbox bars, TikTok/IG corner watermarks, and UI safe margins.

    Returns a dictionary with pixel ``box`` ``(x1, y1, x2, y2)``, ``x``, ``y``,
    ``w``, ``h``, normalized ``norm_box``, ``bars`` inset counts,
    ``watermark_detected``, ``watermark_regions``, ``ui_safe_box``, and ``cropped``.
    """
    luma, rgb = _to_luma(frame)
    h, w = luma.shape
    keep_ratio = max(0.15, min(0.95, float(min_keep_ratio)))

    top = bottom = left = right = 0
    if remove_bars:
        while top < h and _is_bar_line(luma[top, :], float(bar_threshold)):
            top += 1
        while bottom < h - top and _is_bar_line(luma[h - 1 - bottom, :], float(bar_threshold)):
            bottom += 1
        # If the entire frame is dark/uniform (e.g. fade-to-black), do not collapse
        if (h - top - bottom) < int(round(h * keep_ratio)):
            top = bottom = 0

        v_slice = luma[top: h - bottom, :]
        while left < w and _is_bar_line(v_slice[:, left], float(bar_threshold)):
            left += 1
        while right < w - left and _is_bar_line(v_slice[:, w - 1 - right], float(bar_threshold)):
            right += 1
        if (w - left - right) < int(round(w * keep_ratio)):
            left = right = 0

    x1, y1, x2, y2 = left, top, w - right, h - bottom

    watermark_regions: list[str] = []
    if remove_watermark:
        cw = x2 - x1
        ch = y2 - y1
        band_h = max(4, int(round(ch * 0.09)))
        band_w = max(8, int(round(cw * 0.30)))
        if ch >= band_h * 3 and cw >= band_w * 2:
            sub_luma = luma[y1:y2, x1:x2]
            sub_rgb = rgb[y1:y2, x1:x2] if rgb is not None else None
            corners = (
                ("top_left", sub_luma[:band_h, :band_w], sub_luma[band_h: band_h * 2, :band_w],
                 sub_rgb[:band_h, :band_w] if sub_rgb is not None else None),
                ("top_right", sub_luma[:band_h, cw - band_w:], sub_luma[band_h: band_h * 2, cw - band_w:],
                 sub_rgb[:band_h, cw - band_w:] if sub_rgb is not None else None),
                ("bottom_left", sub_luma[ch - band_h:, :band_w], sub_luma[ch - band_h * 2: ch - band_h, :band_w],
                 sub_rgb[ch - band_h:, :band_w] if sub_rgb is not None else None),
                ("bottom_right", sub_luma[ch - band_h:, cw - band_w:], sub_luma[ch - band_h * 2: ch - band_h, cw - band_w:],
                 sub_rgb[ch - band_h:, cw - band_w:] if sub_rgb is not None else None),
            )
            for region_name, patch, inner, rgb_patch in corners:
                if _detect_corner_watermark(patch, inner, rgb_patch):
                    watermark_regions.append(region_name)

            new_y1, new_y2 = y1, y2
            if any(r.startswith("top_") for r in watermark_regions):
                new_y1 = min(y2 - int(round(h * keep_ratio)), y1 + band_h)
            if any(r.startswith("bottom_") for r in watermark_regions):
                new_y2 = max(new_y1 + int(round(h * keep_ratio)), y2 - band_h)
            if new_y2 - new_y1 >= int(round(h * keep_ratio)):
                y1, y2 = new_y1, new_y2

    # Compute recommended platform UI safe bounds
    plat_key = "default"
    if platform:
        try:
            plat_key = normalize_platform(platform)
        except ValueError:
            plat_key = "default"
    ml, mt, mr, mb = PLATFORM_UI_SAFE_MARGINS[plat_key]
    sx1 = int(round(w * ml))
    sy1 = int(round(h * mt))
    sx2 = max(sx1 + 1, w - int(round(w * mr)))
    sy2 = max(sy1 + 1, h - int(round(h * mb)))
    ui_safe_box = (sx1, sy1, sx2, sy2)

    if apply_ui_safe_margin:
        ix1, iy1 = max(x1, sx1), max(y1, sy1)
        ix2, iy2 = min(x2, sx2), min(y2, sy2)
        if (ix2 - ix1) >= int(round(w * keep_ratio)) and (iy2 - iy1) >= int(round(h * keep_ratio)):
            x1, y1, x2, y2 = ix1, iy1, ix2, iy2

    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(x1 + 1, min(w, int(x2)))
    y2 = max(y1 + 1, min(h, int(y2)))

    return {
        "x": x1,
        "y": y1,
        "w": x2 - x1,
        "h": y2 - y1,
        "box": (x1, y1, x2, y2),
        "norm_box": (
            round(x1 / float(w), 4),
            round(y1 / float(h), 4),
            round(x2 / float(w), 4),
            round(y2 / float(h), 4),
        ),
        "frame_size": (w, h),
        "bars": {"top": top, "bottom": bottom, "left": left, "right": right},
        "watermark_detected": bool(watermark_regions),
        "watermark_regions": watermark_regions,
        "ui_safe_box": ui_safe_box,
        "cropped": (x1, y1, x2, y2) != (0, 0, w, h),
    }


def measure_viral_reference_video(
    video_path: str | Path,
    *,
    max_seconds: float = 15.0,
    sample_fps: float = 10.0,
) -> dict[str, Any] | None:
    """Measure REAL cut rhythm, pacing contrast, and color profile from a viral edit clip.

    Samples frames via OpenCV (fast, bounded to ``max_seconds``) and extracts:
      - ``cut_times``: detected shot boundaries in seconds
      - ``median_shot_length``: true measured median cut duration
      - ``intro_vs_drop_ratio``: opening shot length / fast-section shot length
      - ``color_profile``: measured ``luminance``, ``contrast``, ``saturation``, ``bw_ratio``
      - ``is_vertical``, ``duration``
    """
    try:
        import cv2
        from pathlib import Path
    except ImportError:
        return None
    p = Path(video_path)
    if not p.is_file() or p.stat().st_size < 1024:
        return None
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not math.isfinite(fps) or fps <= 1.0 or fps > 240.0:
            fps = 30.0
        stride = max(1, int(round(fps / max(2.0, float(sample_fps)))))
        max_frames = int(round(fps * float(max_seconds)))
        idx = 0
        prev_hist = None
        prev_small = None
        cut_times: list[float] = []
        lums: list[float] = []
        contrasts: list[float] = []
        sats: list[float] = []
        bw_frames = 0
        sampled = 0
        w0, h0 = 0, 0

        while idx < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % stride == 0:
                h0, w0 = frame.shape[:2]
                small = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA)
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                gray = hsv[..., 2]
                sat = hsv[..., 1]
                hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
                cv2.normalize(hist, hist)
                t_now = idx / fps
                if prev_hist is not None and prev_small is not None:
                    corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                    mad = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
                    if (corr < 0.62 and mad > 20.0) or mad > 40.0 or corr < 0.25:
                        if not cut_times or (t_now - cut_times[-1]) >= 0.14:
                            cut_times.append(round(t_now, 3))
                prev_hist = hist
                prev_small = small
                lums.append(float(np.mean(gray)) / 255.0)
                contrasts.append(float(np.std(gray)) / 128.0)
                s_mean = float(np.mean(sat)) / 255.0
                sats.append(s_mean)
                if s_mean < 0.08:
                    bw_frames += 1
                sampled += 1
            idx += 1
    finally:
        cap.release()

    if sampled < 4:
        return None
    dur = idx / fps
    boundaries = [0.0, *cut_times, dur]
    shot_durs = [b - a for a, b in zip(boundaries[:-1], boundaries[1:]) if b - a >= 0.12]
    med_shot = float(np.median(shot_durs)) if shot_durs else min(2.0, dur)
    intro_shot = float(shot_durs[0]) if shot_durs else med_shot
    fast_shots = sorted(shot_durs)[max(0, len(shot_durs) // 4): max(1, len(shot_durs) // 2 + 1)]
    fast_med = float(np.median(fast_shots)) if fast_shots else med_shot
    return {
        "duration": round(dur, 2),
        "is_vertical": bool(h0 > w0),
        "cut_count": len(cut_times),
        "cut_times": cut_times,
        "median_shot_length": round(med_shot, 3),
        "intro_shot_length": round(intro_shot, 3),
        "intro_vs_drop_ratio": round(intro_shot / max(0.15, fast_med), 3),
        "color_profile": {
            "luminance": round(float(np.mean(lums)), 4),
            "contrast": round(float(np.mean(contrasts)), 4),
            "saturation": round(float(np.mean(sats)), 4),
            "bw_ratio": round(bw_frames / max(1, sampled), 4),
        },
    }


def deconstruct_top_viral_edits(
    top_performers: Sequence[dict[str, Any]],
    cache_dir: str | Path,
    *,
    max_samples: int = 2,
    ytdlp_prefix: Sequence[str] | None = None,
    timeout: float = 25.0,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Sample up to ``max_samples`` top viral edits (video-only, <=15s) and extract real editing measurements.

    Caches measurements by URL hash under ``<cache_dir>/viral_dna/`` so repeated
    prompts reuse measured style profiles instantly without re-downloading.
    """
    if not top_performers or max_samples <= 0:
        return {"measured_count": 0, "samples": []}
    import hashlib
    import tempfile
    from pathlib import Path
    dna_dir = Path(cache_dir) / "viral_dna"
    dna_dir.mkdir(parents=True, exist_ok=True)
    prefix = list(ytdlp_prefix) if ytdlp_prefix else [sys.executable, "-m", "yt_dlp"]
    samples: list[dict[str, Any]] = []

    for row in list(top_performers)[: max_samples * 2]:
        if len(samples) >= max_samples or _deadline_expired(deadline):
            break
        if not isinstance(row, dict):
            continue
        url = str(row.get("url") or "").strip()
        if not url.startswith(("https://", "http://")):
            continue
        key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        cache_json = dna_dir / f"{key}.json"
        if cache_json.is_file():
            try:
                cached = json.loads(cache_json.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached.get("median_shot_length"):
                    samples.append(cached)
                    continue
            except (OSError, ValueError):
                pass
        with tempfile.TemporaryDirectory(prefix=f"vdna_{key}_", dir=str(dna_dir)) as td:
            out_tmpl = str(Path(td) / "ref.%(ext)s")
            cmd = [
                *prefix,
                "-f", "bv[height<=720][acodec=none]/bv[acodec=none]/bv[height<=720]/worstvideo",
                "--download-sections", "*0-15",
                "--no-playlist",
                "--max-filesize", "12M",
                "--socket-timeout", "10",
                "--retries", "1",
                "--no-warnings",
                "-o", out_tmpl,
                "--", url,
            ]
            try:
                subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=float(timeout), check=False)
            except (OSError, subprocess.SubprocessError):
                continue
            vids = [p for p in Path(td).iterdir() if p.is_file() and p.stat().st_size > 2048]
            if not vids:
                continue
            measured = measure_viral_reference_video(vids[0], max_seconds=15.0)
            if measured:
                measured["platform"] = row.get("platform")
                measured["title"] = str(row.get("title") or "")[:100]
                measured["views"] = row.get("views", 0)
                try:
                    cache_json.write_text(json.dumps(measured), encoding="utf-8")
                except OSError:
                    pass
                samples.append(measured)

    if not samples:
        return {"measured_count": 0, "samples": []}
    return {
        "measured_count": len(samples),
        "samples": samples,
        "median_shot_length": round(float(np.median([s["median_shot_length"] for s in samples])), 3),
        "intro_vs_drop_ratio": round(float(np.median([s["intro_vs_drop_ratio"] for s in samples])), 3),
        "color_profile": {
            "luminance": round(float(np.mean([s["color_profile"]["luminance"] for s in samples])), 4),
            "contrast": round(float(np.mean([s["color_profile"]["contrast"] for s in samples])), 4),
            "saturation": round(float(np.mean([s["color_profile"]["saturation"] for s in samples])), 4),
            "bw_ratio": round(float(np.mean([s["color_profile"]["bw_ratio"] for s in samples])), 4),
        },
    }


from . import social_web as web
from .acquisition import normalized
def _num(v):
    try:
        n=float(v)
        return max(0.,min(n,1e12)) if math.isfinite(n) else 0.
    except (TypeError,ValueError,OverflowError):
        return 0.

def _catalog(platform,subject,purpose,limit,deadline):
    path=Path(os.environ.get('EDITOR_DATA') or Path.cwd())/'social-catalog.json'
    try:
        if path.is_symlink() or path.stat().st_size>4_000_000:
            return []
        rows=json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError,OSError):
        return []
    if not isinstance(rows,list) or limit<=0:
        return []
    term=normalized(subject)
    matches=[]
    for row in rows[:5000]:
        if deadline is not None and time.monotonic()>=deadline:
            break
        if not isinstance(row,dict) or row.get('platform')!=platform or row.get('authorized') is not True:
            continue
        vid=str(row.get('id',''))
        pair=web.identity(row.get('url'),platform)
        if not pair or vid!=pair[0] or row.get('purpose','raw')!=purpose:continue
        url=pair[1]
        title=str(row.get('title',''))[:240]
        topic=normalized(str(row.get('subject',''))+' '+title)
        if not url or not term or term.replace(' ','') not in topic.replace(' ',''):
            continue
        matches.append(dict(id=vid,url=url,title=title,channel=str(row.get('channel',''))[:120],
                            duration=_num(row.get('duration')),views=_num(row.get('views')),
                            likes=_num(row.get('likes')),platform=platform,site=platform,
                            song=str(row.get('song') or '')[:120],purpose=purpose,discovery='catalog'))
    return matches[:limit]


def public_search(platform,query,limit=12,deadline=None,*,live=False,purpose=None,cancel=None,**_):
    subject,purpose=web.split_query(query,purpose)
    if deadline is not None and time.monotonic()>=deadline:
        return web.Results(status='timeout')
    try:
        local=_catalog(platform,subject,purpose,limit,deadline)
    except (OSError,ValueError,TypeError,OverflowError,RecursionError):
        local=[]
    mode=os.getenv('EDITOR_SOCIAL_SEARCH','auto').strip().lower()
    if not live or mode!='auto' or (purpose=='raw' and local):
        return web.Results(local,status='ok' if local else 'catalog only' if mode!='auto' else 'empty',
                           source='catalog' if local else '')
    remote=web.discover(platform,subject,purpose,limit,deadline,cancel)
    seen=set()
    rows=[]
    for row in [*local,*remote]:
        if row['id'] not in seen:
            seen.add(row['id'])
            rows.append(row)
    src='+'.join(s for s in ('catalog' if local else '',remote.source) if s)
    return web.Results(rows[:limit],status='ok' if rows else remote.status,
                       source=src,cached=remote.cached,attempts=remote.attempts)


def describe(rows):
    return dict(count=len(rows),status=getattr(rows,'status','ok' if rows else 'empty'),
                source=getattr(rows,'source',''),cached=bool(getattr(rows,'cached',False)),
                attempts=dict(getattr(rows,'attempts',{})))


def ordered(rows,limit=None,*,order=web.ORDER):
    """Allocate early slots in priority order, then rotate for breadth."""
    groups={p:[] for p in order}
    for r in rows:
        key=web.platform(r)
        if key in groups:
            groups[key].append(r)
    from itertools import zip_longest
    return [r for batch in zip_longest(*groups.values()) for r in batch if r is not None][:limit]


def status_line(status):
    parts=[]
    for key in (status or {}):
        if key not in web.NAMES:continue
        info=status.get(key)
        if not isinstance(info,dict):continue
        n=info.get('count',0)
        note=str(info.get('source') or '') if n else info.get('status','empty')
        if info.get('cached'):note=(note+' cached').strip()
        parts.append(f"{web.NAMES[key]} {n}"+(f" ({note})" if note else ''))
    return ' · '.join(parts)
