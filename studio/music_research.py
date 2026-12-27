"""Find useful sections of an authorized recording. Public inputs are timing metadata only."""
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np


def _text(value):
    if not isinstance(value, str):
        return ''
    text = unicodedata.normalize("NFKC", value).casefold()
    return ' '.join(re.findall(r'[^\W_]+', text))


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _sidecar(path, ext, limit):
    if not path:
        return None
    try:
        path = Path(path)
        for candidate in (path.with_suffix(path.suffix + ext), path.with_suffix(ext)):
            if candidate.is_symlink() or not candidate.is_file() or candidate.stat().st_size > limit:
                continue
            return candidate.read_text(encoding="utf-8-sig")
    except (OSError, ValueError, TypeError):
        return None


def owner_lyrics(path, duration, parse):
    """Keep sidecar text local. A line with multiple cue times is legal LRC."""
    data = _sidecar(path, ".lrc", 128 * 1024)
    if not data:
        return []
    try:
        offset = re.search(r'(?i)\[offset\s*:\s*([+-]?\d{1,6})\]', data)
        delta = int(offset[1]) / 1000 if offset else 0
        lines = [(t - delta, words[:350]) for t, words in parse(data) if 0 <= t - delta < duration]
        return lines[:2000]
    except (ValueError, TypeError, OverflowError):
        return []


def owner_hints(path, duration):
    """Read optional hook markers from the recording's own JSON sidecar."""
    try:
        data = json.loads(_sidecar(path, '.json', 16384) or '{}')
    except (ValueError, RecursionError):
        return []
    if not isinstance(data, dict) or not isinstance(data.get('hooks'), list):
        return []
    return sorted({v for x in data['hooks'][:32] if (v := _number(x)) is not None and 0 <= v < duration})


def recurring_sections(music, hz=100):
    """Compare two-bar accent profiles. Suppress loops and require separated repeats."""
    acc = music.get('acc') or {}
    bars = np.asarray(music.get('downbeats_abs', []), dtype=float)
    if bars.ndim != 1 or len(bars) < 8 or not np.isfinite(bars).all() or np.any(np.diff(bars) <= 0):
        return []
    indices = np.unique(np.linspace(0, len(bars)-3, min(len(bars)-2, 192)).round().astype(int))
    starts, ends = bars[indices], bars[indices + 2]
    valid = (starts >= 0) & (ends <= music['dur']) & (ends-starts >= 2.) & (ends-starts <= 10.)
    starts, ends = starts[valid], ends[valid]
    if len(starts) < 6:
        return []
    # Average eight bins per beat, using integral sums to avoid sampling bias at tempo changes.
    grid = (np.linspace(starts, ends, 65).T * hz).round().astype(int)
    features = []
    for key in ('energy', 'bass', 'kick', 'snare', 'vocal', 'hat'):
        track = np.asarray(acc.get(key, []), dtype=np.float32)
        if track.ndim != 1 or len(track) < grid.max() or not np.isfinite(track).all():
            continue
        sums = np.concatenate(([0.], np.cumsum(track, dtype=float)))
        vec = np.diff(sums[grid], axis=1) / np.maximum(1, np.diff(grid, axis=1))
        spread = vec.std()
        if spread < .025:
            continue
        # The repeated four-on-the-floor grid is not itself a distinctive refrain.
        features.append(np.clip((vec - np.median(vec, axis=0)) / spread, -3., 3.))
    if len(features) < 2:
        return []
    vectors = np.hstack(features)
    norm = np.linalg.norm(vectors, axis=1)
    vectors /= np.maximum(norm[:, None], 1e-6)
    sim = vectors @ vectors.T
    gap = abs(starts[:, None]-starts)
    distant = gap >= np.maximum(ends-starts, (ends-starts)[:, None]) * 1.8
    strong = norm >= .34 * np.sqrt(vectors.shape[1])
    sim[~(distant & strong[:,None] & strong)] = -1
    peaks = sim.max(axis=1)
    if (peaks > .8).mean() > .83 or not (peaks >= .78).any():
        return []
    result = []
    for i in np.argsort(-peaks, kind='stable'):
        if peaks[i] < .78 or len(result) >= 8:
            break
        j = int(np.argmax(sim[i]))
        if (sim[i] > .75).sum() > .32 * len(starts):
            continue
        for k in (i, j):
            if all(abs(t-starts[k]) > .8*(ends[k]-starts[k]) for t in result):
                result.append(float(starts[k]))
    return sorted(result[:8])


def recording_identity(name, row):
    """For public timing queries require artist and title explicitly tied to the named track."""
    if not isinstance(name, str) or not name.strip() or len(name)>170 or not isinstance(row, dict):
        return None
    artist, title = _text(row.get('artist')), _text(row.get('title'))
    if artist == 'editorai originals':
        return None
    if not artist:
        parts = re.split(r'\s+[-–—]\s+', name, maxsplit=1)
        if len(parts) != 2:
            return None
        artist, title = map(_text, parts)
    if not artist or not title or artist == title or _text(name) not in (title, artist+' '+title, title+' by '+artist):
        return None
    return artist, title


def _same_recording(row, identity, duration):
    if not isinstance(row, dict) or not identity:
        return False
    actual = _number(row.get('duration'))
    if not actual or abs(duration - actual) > min(1.5, max(.65, duration*.004)):
        return False
    artist, title = identity
    channel = re.sub(r'\s+(?:topic|official|vevo)$', '', _text(row.get('channel') or row.get('uploader')))
    if channel != artist and channel != artist+'vevo':
        return False
    video_title = re.sub(r'\s+(?:official (?:audio|visualizer)|audio only)$', '', _text(row.get('title')))
    if video_title not in (title, artist+' '+title):
        return False
    if _text(row.get('track')) not in ('', title) or _text(row.get('artist')) not in ('', artist):
        return False
    return isinstance(row.get('id'), str) and bool(re.fullmatch(r'[A-Za-z0-9_-]{11}', row['id']))


def candidate_id(rows, identity, duration):
    matches = {r['id'] for r in rows[:8] if _same_recording(r, identity, duration)}
    return matches.pop() if len(matches) == 1 else None


def replay_cues(meta, identity, duration, expected_id):
    """Reject ambiguous versions, malformed timelines, flat maps and unsupported peaks."""
    if not _same_recording(meta, identity, duration) or meta.get('id') != expected_id:
        return []
    heat = meta.get('heatmap')
    if not isinstance(heat, list) or not 12 <= len(heat) <= 512:
        return []
    bins = []
    end = 0.
    for raw in heat:
        if not isinstance(raw, dict):
            return []
        a, b, weight = (_number(raw.get(key)) for key in ('start_time', 'end_time', 'value'))
        if (None in (a, b, weight) or not 0 <= a < b <= meta['duration']+.1 or
                abs(end - a) > .3 or not 0 <= weight <= 1 or b-a > duration*.12):
            return []
        bins.append(((a + b)/2, weight))
        end = b
    if end < meta['duration']*.95:
        return []
    threshold = max(.60, float(np.median([w for _, w in bins]))+.23)
    hits = []
    for i, (t, weight) in sorted(enumerate(bins), key=lambda x: -x[1][1]):
        if weight < threshold or not .03*duration < t < duration-1.5 or not 0 < i < len(bins)-1:
            continue
        if weight < max(bins[i-1][1], bins[i+1][1]):
            continue
        if all(abs(t-prior)>max(4, duration*.045) for prior in hits):
            hits.append(round(t, 3))
    return hits[:3]


def section_starts(hints, length, downbeats):
    """Replay bins are coarse. Anchor lead-ins to the closest musical boundary."""
    beats = np.asarray(downbeats, dtype=float)
    for cues in hints.values():
        for cue in cues:
            for fraction in (0., .18, .35):
                start = cue - length*fraction
                if beats.size:
                    nearest = beats[np.argmin(abs(beats-start))]
                    if abs(nearest-start) <= min(1.5, .15*length):
                        start = nearest
                yield start


def bonus(hints, start, length):
    total, why = 0., []
    for kind, desc, weight in (('owner', 'owner hook marker', .72),
                               ('repeat', 'recurring musical section', .36),
                               ('replay', 'public replay peak', .28)):
        # No credit if the section is over before its cue has had time to land.
        positions = [(cue-start)/length for cue in hints.get(kind, ()) if start <= cue <= start+.80*length]
        if positions:
            total += weight * max(1.-abs(pos-.24) for pos in positions)
            why.append(desc)
    return min(1., total), why


def mark_instrumental(music, originals):
    """The launcher verifies the bundled instrumentals. Ignore tonal false positives only there."""
    if not originals or not music.get("path"):
        return
    try:
        path=Path(music["path"])
        if (path.is_symlink() or not path.is_file() or
                path.resolve(strict=True).parent != Path(originals).resolve(strict=True)):
            return
    except (OSError,ValueError,RuntimeError):
        return
    music["instrumental"]=True
    acc=music.get("acc")
    if acc is not None:
        for key in ("vocal","vocal_raw"):
            if key in acc:
                acc[key]=np.zeros_like(acc[key])
