"""Music audition, excerpt ranking, and optional online trending audio resolution."""
import hashlib
from functools import lru_cache
import unicodedata
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import random
import subprocess

import numpy as np

from .sections import classify_song_vibe
from .speech import Cancelled

GENRES=('phonk','trap','electronic','techno','hip hop','orchestral','cinematic','ambient','piano','synthwave','rock','drum and bass')

STARTER_FALLBACK_SOURCE = "generated starter beat"
STARTER_FALLBACK_LABEL = "generated starter beat — add MP3s to music-library for your own songs"
TRENDING_AUDIO_SOURCE = "trending edit research"


def direction(brief, motion, reference_bpm, trends):
    text=brief.lower()
    soft=re.search(r'\b(?:calm|slow|smooth|sad|emotional|tribute|luxury|melanchol\w*|relax\w*|gentle)\b',text)
    hard=re.search(r'\b(?:insane|fast|aggress\w*|hardest|hard edit|velocity|phonk|explosive|hype)\b',text)
    target=.18 if soft else .94 if hard else .28+.46*motion
    genres=[g for g in GENRES if re.search(r'\b'+re.escape(g)+r'\b', text)]
    if not genres:
        if soft:
            genres=['piano','ambient']
        elif re.search(r'\b(?:football|soccer|basketball|nba|ufc|mma|sports?|fight|boxing|combat|action|gym|workout)\b',text):
            genres=['phonk','trap']
            target=max(.8,target)
        elif re.search(r'\b(?:cars?|bmw|porsche|ferrari|mercedes|drift|race|racing|auto|automotive|lamborghini|supercar)\b',text):
            genres=['synthwave','techno']
        elif re.search(r'\b(?:rap|rapper|drill|hip[\s-]?hop)\b',text):
            genres=['hip hop','trap']
        elif re.search(r'\b(?:aura|dark|villain|sigma|batman|noir|moody)\b',text):
            genres=['synthwave','trap']
        else:
            genres=['electronic','rock'] if target>.55 else ['cinematic','ambient']
    # Prioritize the requested emotional job over a technical preset family.
    # A quiet watch reveal and a comeback can both be "cinematic".
    tags=[]
    if re.search(r'\b(luxury|quiet|fragrance|perfume|jewelry|elegant|minimal|precision)\b',text) and not hard:
        target=.27
        tags=['luxury','minimal','quiet','ambient']
        genres=['ambient','electronic']+genres
    elif re.search(r'\b(tribute|emotional|legacy|comeback|inspiring|memories|sad|nostalgic)\b',text):
        target=.36
        tags=['emotional','legacy','build','orchestral']
        genres=['orchestral','piano']+genres
    elif re.search(r'\b(smooth|dance|fashion|groove|funk|rhythmic|flow|disco|runway)\b',text):
        target=.63
        tags=['smooth','flow','house','funk']
        genres=['house','funk','electronic']+genres
    elif hard or re.search(r'\b(football|basketball|fitness|gym|car|racing|dark aura|impact|boxing|hype)\b',text):
        target=max(.82,target)
        tags=['impact','aggressive','sports','industrial']
    for row in trends[:6]:
        if row.get('channels',0)>=2 and (row.get('newest_days') or 0)<=90 and row.get('newest_days') is not None:
            genres.extend(g for g in GENRES if g in row['title'].lower())
    bpm=72+86*target
    if isinstance(reference_bpm,(float,int)) and 60<=reference_bpm<=200:
        bpm=.75*bpm+.25*reference_bpm
    return dict(genres=list(dict.fromkeys(genres))[:4],energy=target,bpm=round(bpm),intent_tags=tags)


def trend_fit(text,trends):
    return max((min(.3,.06*r['channels']) for r in trends[:8]
                if len(r.get('title',''))>=8 and r['title'].casefold() in text.casefold()),default=0)


AUDIO_EXT = frozenset((".mp3",".wav",".flac",".m4a",".ogg",".opus",".aac",".aiff"))


def library_path(cache):
    """The owner authorizes this folder once; historical downloads are excluded."""
    if os.getenv("EDITOR_MUSIC_LIBRARY"):
        return Path(os.environ["EDITOR_MUSIC_LIBRARY"])
    owner=Path(cache).parent/"music-library"
    originals=os.getenv("EDITOR_ORIGINALS_LIBRARY")
    if originals and os.getenv("EDITOR_NO_STARTER_BEAT","").strip().lower() not in ("1","true","yes","on") and not inventory(owner):
        return Path(originals)
    return owner


def normal_name(value):
    return " ".join(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",str(value)).casefold()))


@lru_cache(maxsize=5000)
def _audio_tags(path, size, modified, changed):
    """Read library metadata without decoding or retaining audio and cover art."""
    try:
        from mutagen import File
        file=File(path,easy=True)
        if not file or not file.tags:
            return "", "", ()
        def values(name):
            raw=file.tags.get(name,[])
            raw=getattr(raw,"text",raw)
            if isinstance(raw,str):
                raw=[raw]
            return tuple(" ".join(x.split())[:160] for x in raw[:8] if isinstance(x,str) and x.strip())
        title=values("title") or values("TIT2")
        artist=values("artist") or values("TPE1")
        genre=values("genre") or values("TCON")
        return next(iter(title),""),next(iter(artist),""),genre
    except Exception:
        # Metadata is optional. Corrupt tags must not take down the entire library.
        return "", "", ()


_STYLE_WORDS = frozenset(GENRES + ("luxury","minimal","quiet","emotional","legacy","build","smooth",
    "flow","house","funk","impact","aggressive","sports","industrial","dark","dance","drill","pop"))


def taste_tags(row):
    """Only store a fixed music vocabulary in feedback, never folder names or free text."""
    tags = row.get("tags")
    if not isinstance(tags,(list,tuple)):
        return []
    text=" "+normal_name(" ".join(x for x in tags[:24] if isinstance(x,str)))+" "
    return sorted(word for word in _STYLE_WORDS if " "+word+" " in text)


def music_preferences(rated, category):
    """Small deviations from this chat's usual rating, conditioned on the subject category."""
    relevant=[]
    for row in rated:
        if (row.get("category")!=category or type(row.get("rating")) is not int or
                not 1<=row["rating"]<=5 or not isinstance(row.get("music_tags"),list)):
            continue
        tags={tag for tag in row["music_tags"] if isinstance(tag,str) and tag in _STYLE_WORDS}
        if tags:
            relevant.append((row["rating"],tags))
    if len(relevant)<8:
        return {}
    baseline=sum(v for v,_ in relevant)/len(relevant)
    result={}
    for tag in _STYLE_WORDS:
        values=[v for v,tags in relevant if tag in tags]
        if len(values)>=4 and len(relevant)-len(values)>=3:
            delta=sum(v-baseline for v in values)/(5+len(values))
            if abs(delta)>.08:
                result[tag]=round(min(.25,max(-.25,.25*delta)),3)
    return result


def preference_fit(row, preferences):
    if not preferences:
        return 0.
    weights=[preferences[tag] for tag in taste_tags(row) if tag in preferences]
    return sum(weights)/len(weights) if weights else 0.


def inventory(root):
    root=Path(root)
    if not root.is_dir():
        return []
    media=[]
    for base,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=sorted(d for d in dirs if not (Path(base)/d).is_symlink())
        for name in sorted(files):
            path=Path(base)/name
            if len(media)>=5000:
                return media
            try:
                if path.suffix.casefold() not in AUDIO_EXT or path.is_symlink() or not path.is_file():
                    continue
                stat=path.stat()
                if not 0<stat.st_size<=512*1024*1024: continue
                title,artist,genre=_audio_tags(str(path.resolve()),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
                row=dict(title=title or path.stem,artist=artist,tags=[str(path.parent.relative_to(root)),*genre],
                         source="authorized local library",filename=path.name)
                sidecar=path.with_suffix(path.suffix+".json")
                if sidecar.is_file() and not sidecar.is_symlink() and sidecar.stat().st_size<=16384:
                    try: meta=json.loads(sidecar.read_text(encoding="utf-8"))
                    except (OSError,ValueError,TypeError,RecursionError): meta={}
                    if isinstance(meta,dict):
                        for k in ("title","artist"):
                            if isinstance(meta.get(k),str) and meta[k].strip(): row[k]=meta[k][:160]
                        if isinstance(meta.get("tags"),list):
                            row["tags"] += [t[:80] for t in meta["tags"][:20] if isinstance(t,str)]
                media.append((path,row))
            except (OSError,ValueError,TypeError):
                continue
    return media


def fingerprint(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def exact_named(root, name):
    """Never silently pick a remix, other artist, or ambiguous title."""
    key=normal_name(name)
    found={}
    for path,row in inventory(root):
        filename=normal_name(path.stem)
        title,artist=normal_name(row["title"]),normal_name(row["artist"])
        versions={"remix","mix","slowed","reverb","sped","live","demo","instrumental","acoustic",
                  "nightcore","cover","karaoke","remaster","remastered","extended","edit","version"}
        # Metadata copied from a plain studio recording must not erase a filename's version.
        extra_versions=(set(filename.split())-set((artist+" "+title).split())) & versions
        names={filename}
        if not extra_versions:
            names.add(title)
            if artist:
                names.update((artist+" "+title,title+" by "+artist))
        if not key or key not in names: continue
        try:
            digest=fingerprint(path)
        except OSError:
            continue
        found[digest]=(path,dict(row,id=digest))
    if len(found)>1:
        raise ValueError("Multiple recordings match that title; specify the recording or upload it")
    return next(iter(found.values()),None)


def audible_excerpt(mus, start, seconds):
    """Require measured audible energy *inside* the automatic audition.

    A whole-track peak may be outside the chosen excerpt. Use only 0.5 s
    RMS bins fully inside it so an adjacent loud intro cannot leak across
    a boundary. A single measured audible bin suffices: retain quiet builds,
    breathers and deliberate silence. This is not a musical-quality score.
    """
    dur = float(mus['dur'])
    start = float(start)
    end = start + seconds
    if not (math.isfinite(dur) and 0 <= start < end <= dur + 1e-6):
        return False
    rms = np.asarray(mus['rms'], dtype=float)
    if rms.ndim != 1:
        return False
    window = rms[math.ceil(2*start-1e-7):math.floor(2*end+1e-7)]
    return bool(np.any(np.isfinite(window) & (window >= -55)))


def rms_needs_meter(energy,style):
    """Same timed-brief admission requirement for ranking and audition."""
    style=style or {}
    return energy>=.8 or (style.get('rate') or 0.)>3.5 or bool(style.get('require_metered'))


def rms_backed_window(mus,seconds,sample_rate=48000,*,exact_start=None,prefer_metered=False):
    """One bounded legal alternate from complete measured RMS bins.

    This is used only when all existing section candidates are inaudible.
    Require a majority of measured bins, an audible opening and at least
    a second of consecutive audible evidence, with no unexplained silence
    longer than one second. Unlike a known structural build, an isolated
    pulse or long unknown hole cannot justify rescue.
    No rhythm, chorus, lyric or drop inferred from power alone.
    On replay, validate the locked sample without looking elsewhere.
    Timed briefs rank genuinely supported metered intervals first.
    If none qualify, retain the best RMS-only interval solely so the
    audition gate can report why it is unsuitable.
    """
    dur=float(mus["dur"])
    seconds=float(seconds)
    if not (math.isfinite(dur) and math.isfinite(seconds) and 1.<=seconds<=dur and sample_rate>0):
        return None
    rms=np.asarray(mus["rms"],dtype=float)
    if rms.ndim!=1:
        return None
    # Automatic auditions decode at most the first 240 seconds; never
    # rank an unmeasured or out-of-bounds section.
    bins=min(len(rms),math.floor(dur*2+1e-7),480)
    last=math.floor((dur-seconds)*sample_rate+1e-6)
    if last<0 or bins<2:
        return None
    if exact_start is None:
        starts={round(i*.5*sample_rate) for i in range(bins) if round(i*.5*sample_rate)<=last}
        starts.add(last)  # legal fractional tail, if its full bins are measured
    else:
        try:
            value=float(exact_start)
            if not math.isfinite(value):
                return None
            sample=round(value*sample_rate)
        except (TypeError,ValueError,OverflowError):
            return None
        if not (0<=sample<=last and abs(sample/sample_rate-value)<=1e-6):
            return None
        starts={sample}
    best=None
    for sample in sorted(starts):
        start=sample/sample_rate
        lo=math.ceil(2*start-1e-7)
        hi=math.floor(2*(start+seconds)+1e-7)
        if not (0<=lo<hi<=bins and hi-lo>=2):
            continue
        observed=rms[lo:hi]
        if not np.isfinite(observed).all():
            continue
        audible=observed>=-55.
        n=int(audible.sum())
        if (n*2<len(observed) or not np.any(audible[:2])
                or not np.any(audible[:-1]&audible[1:])
                or np.any(~audible[:-2]&~audible[1:-1]&~audible[2:])):
            continue
        coverage=n/len(observed)
        meter=bool(prefer_metered and measured_beat_support(mus,start,seconds))
        score=(meter,coverage,n,-sample)
        if best is None or score>best[0]:
            best=(score,dict(start=start,score=coverage,
                why=f"RMS-backed alternate ({n}/{len(observed)} measured audible bins; structural timing unverified)",
                section_evidence="rms-backed"))
    return None if best is None else best[1]


def measured_beat_support(mus,start,seconds):
    """Actual onset-strength pairs inside measured audio, not a fallback grid."""
    times=np.asarray(mus.get("beats_abs",[]),dtype=float)
    gains=np.asarray(mus.get("strength_abs",[]),dtype=float)
    rms=np.asarray(mus.get("rms",[]),dtype=float)
    if (times.ndim!=1 or gains.shape!=times.shape or rms.ndim!=1
            or not len(times) or not len(rms) or not np.isfinite(times).all()
            or np.any(np.diff(times)<=0)):
        return False
    valid=(times>=start)&(times<start+seconds)&np.isfinite(gains)&(gains>=.3)
    t=times[valid]
    ix=np.floor(2*t).astype(int)
    ok=(ix>=0)&(ix<len(rms))
    t=t[ok];ix=ix[ok]
    t=t[np.isfinite(rms[ix])&(rms[ix]>=-55.)]
    return bool(len(t)>=4 and t[-1]-t[0]>=.8 and np.all(np.diff(t)>=.1))


def audition(items,profile,trends,seconds,avoid,prepare,fit,style):
    best=None
    report=[]
    style=dict(style or {}, require_audible_excerpt=True)
    for path,item in items:
        try:
            mus=prepare(path,seconds)
            if not mus or mus['dur']<seconds:
                report.append(dict(title=item['title'],id=item['id'],status="rejected: short, silent or unreadable"))
                continue
            quality,section=fit(mus,seconds,profile['energy'],style)
            if not audible_excerpt(mus, section['start'], seconds):
                report.append(dict(title=item['title'],id=item['id'],status='rejected: no audible excerpt evidence'))
                continue
            rms_only=section.get("section_evidence")=="rms-backed"
            unmetered=rms_only and section.get("metered") is not True
            if unmetered and rms_needs_meter(profile['energy'],style):
                report.append(dict(title=item['title'],id=item['id'],
                    status="rejected: unmetered RMS alternate does not support requested timed treatment",
                    start=section['start'],reason=section.get('why','')))
                continue
            bpm=None if unmetered else float(mus['bpm'])
            delta=0. if unmetered else min(abs(bpm*k-profile['bpm']) for k in (.5,1,2))
            context=' '.join(str(item.get(k,'')) for k in ('title','tags','artist')).lower()
            affinity=max((.55/(i+1) for i,g in enumerate(profile['genres']) if g in context),default=0)
            tag_match=len(set(normal_name(context).split()).intersection(profile.get('intent_tags',())))
            fit_tag=min(.85,tag_match*.28)
            taste=preference_fit(item,style.get("music_preferences"))
            # A trending/credit match earns a bounded preference so real viral
            # songs without genre keywords in their filename can compete fairly
            # against tagged library tracks, while still losing to a much better
            # musical fit or a recent-use avoid penalty (-1.5).
            credit=0.
            if item.get("source")==TRENDING_AUDIO_SOURCE:
                support=min(3,len(set(item.get("platforms") or ())))
                credit=min(1.35,.65+.12*min(4,item.get("uses",0))+.12*support)
            evidence_bonus=max(credit,trend_fit(context,trends))
            value=quality+affinity+fit_tag+evidence_bonus-delta/55+taste
            if not math.isfinite(value):
                report.append(dict(title=item['title'],id=item['id'],status="rejected: invalid section score"))
                continue
            confidence="low" if rms_only or quality<.1 or value<.15 else "measured candidate"
            if item['id'] in avoid[-6:]:
                value-=1.5
            evidence=dict(section_evidence="rms-backed",metered=not unmetered) if rms_only else {}
            shown_bpm=None if unmetered else round(bpm)
            report.append(dict(title=item['title'],id=item['id'],status='auditioned',score=round(value,3),
                               fit=dict(music=round(float(quality),3),genre=round(affinity,3),brief=round(fit_tag,3),
                                        tempo_distance=round(delta,2),recent=item['id'] in avoid[-6:],
                                        **(dict(credit=round(evidence_bonus,3)) if evidence_bonus else {}),
                                        **(dict(feedback=round(taste,3)) if taste else {})),
                               confidence=confidence,start=section['start'],bpm=shown_bpm,
                               reason=section.get('why',''),**evidence))
            if best is None or value>best[0]:
                best=value,mus,dict(item,section=section['start'],why=section['why'],
                                    bpm=shown_bpm,fit_confidence=confidence,**evidence)
        except (ValueError,KeyError,IndexError,TypeError,OSError,subprocess.SubprocessError) as error:
            report.append(dict(title=item['title'],id=item['id'],status='rejected: '+type(error).__name__))
            continue
    if best:
        for record in report:
            record['selected']=record['id']==best[2]['id']
        return best[1],dict(best[2],auditions=report,target=profile)
    return None,None


def pick(cache,wd,brief,motion,ref_bpm,trends,seconds,avoid,online,prepare,fit,style,progress,seed,*,
         exclude_ids=(),credited=(),library=None):
    """Audition authorized existing recordings, using public metadata only for taste.
    No external audio downloads, synthesis or substitution.
    """
    profile=direction(brief,motion,ref_bpm,trends)
    rows=inventory(library_path(cache)) if library is None else list(library)
    if credited:
        paths={p for p,_ in credited}
        # Preserve owner-supplied tags and genre evidence on exact matches.
        by_path=dict(rows)
        merged=[]
        for path,item in credited:
            local=by_path.get(path,{})
            merged.append((path,dict(item,artist=local.get("artist") or item.get("artist",""),
                                     tags=list(local.get("tags",()))+list(item.get("tags",())))))
        rows=merged+[(p,r) for p,r in rows if p not in paths]
    progress=progress or (lambda *a,**k:None)
    if not rows:
        progress("No authorized local soundtrack library available. No music fabricated.")
        return None,None
    def relevance(entry):
        _,row=entry
        text=' '.join(map(str,(row['title'],row['artist'],row['tags']))).casefold()
        style_matches=set(normal_name(text).split()).intersection(profile.get('intent_tags',()))
        return (sum(1/(i+1) for i,g in enumerate(profile['genres']) if g in text)
                +min(.85,len(style_matches)*.28)+trend_fit(text,trends)
                +preference_fit(row,(style or {}).get("music_preferences")))
    ranked=sorted(rows,key=lambda x:(x[1].get("source")==TRENDING_AUDIO_SOURCE,relevance(x)),reverse=True)
    # Audition budgets count distinct recording bytes, not filenames.
    # Otherwise duplicate aliases of one recent/unusable recording can
    # occupy all twelve relevant and eight exploratory *file* slots.
    # Full content fingerprints preserve exact recording identity. Keep
    # scanning bounded (96 ranked + 64 exploratory file probes, at most
    # twenty actual decodes) so alias-heavy libraries cannot stall a job.
    progress(f"Finding distinct authorized recordings in {len(rows)} indexed files.")
    # Failed automatic output verification is not a recent-song taste
    # penalty. A retry may exclude only exact previously failed recording
    # bytes; aliases of those bytes must not occupy the new audition budget.
    excluded={x for x in (exclude_ids or ()) if isinstance(x,str) and re.fullmatch(r"[0-9a-f]{64}",x)}
    seen=set()
    checked=0
    def collect(entries,target,scan_limit):
        nonlocal checked
        result=[]
        for _ in range(scan_limit):
            if len(result)>=target:
                break
            try:
                path,row=next(entries)
            except StopIteration:
                break
            checked+=1
            if checked%24==0:
                progress(f"Checked {checked} local files; {len(seen)} distinct recording candidates found.")
            try: digest=fingerprint(path)
            except OSError: continue
            if digest in seen or digest in excluded: continue
            seen.add(digest)
            result.append((path,dict(row,id=digest)))
        return result

    # Keep the existing relevant-path order and seeded diverse sampling.
    # If aliases fill the ranked scan, let distinct exploratory recordings
    # use the otherwise empty slots, still bounded by the same 20 decodes.
    remaining=iter(ranked)
    top=collect(remaining,12,96)
    rest=list(remaining)
    random.Random(seed).shuffle(rest)
    shortlist=top+collect(iter(rest),20-len(top),64)
    cap_note="; scan bound reached with other files not checked" if len(shortlist)<20 and checked<len(rows) else ""
    progress(f"Auditioning {len(shortlist)} distinct authorized recordings ({checked} indexed files checked{cap_note}).")
    style=dict(style or {},target_energy=profile['energy'])
    return audition(shortlist,profile,trends,seconds,avoid,prepare,fit,style)


def starter_fallback_available():
    """Return True when procedural starter-beat generation is enabled and importable."""
    flag = os.getenv("EDITOR_NO_STARTER_BEAT", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return False
    try:
        from . import score
        return callable(getattr(score, "generate_starter_track", None))
    except Exception:
        return False


def starter_style_for_brief(brief="", motion=0.5, style_hint=None, profile=None, category=None):
    """Map person/category/brief + motion into the best procedural starter style."""
    from . import score

    if style_hint:
        hint_key = str(style_hint).strip().lower().replace("-", "_")
        if hint_key in score.STARTER_STYLES:
            return hint_key

    combined = " ".join(str(x or "") for x in (style_hint, category, brief)).casefold().replace("_", " ")

    # Explicit style/mood cues with word boundaries
    if re.search(r"\b(?:sad|emotional|tribute|cinematic|orchestral|piano|ambient|melanchol\w*|calm|slow|smooth|luxury)\b", combined):
        return "cinematic_emotional"
    if re.search(r"\b(?:phonk|hard\s+phonk|hard\s+edit|football|soccer|basketball|nba|ufc|mma|combat|boxing|fight|sports?|gym|workout|drift|aggressive|drill)\b", combined):
        return "hard_phonk"
    if re.search(r"\b(?:dark\s+aura|aura|dark|moody|villain|sigma|batman|noir|cars?|bmw|porsche|ferrari|mercedes|supercar|automotive|synthwave|techno)\b", combined):
        return "dark_aura"
    if re.search(r"\b(?:velocity|flow|hype|trap|rap|rapper|hip[\s-]?hop|electronic|fast|insane|club|minimal)\b", combined):
        return "velocity_flow"

    # Fall back to picker direction profile / motion energy
    prof = profile if isinstance(profile, dict) else direction(str(brief or ""), float(motion or 0.5), None, [])
    genres = set(prof.get("genres") or ())
    energy = float(prof.get("energy", motion if motion is not None else 0.5))
    if genres & {"piano", "ambient", "cinematic", "orchestral"} or energy <= 0.32:
        return "cinematic_emotional"
    if genres & {"phonk"} or energy >= 0.84:
        return "hard_phonk"
    if genres & {"synthwave", "techno"}:
        return "dark_aura"
    return "velocity_flow"


_GENERIC_AUDIO_RE = re.compile(
    r"^(?:"
    r"original\s+(?:sound|audio|track|music)"
    r"|son\s+original"
    r"|sonido\s+original"
    r"|som\s+original"
    r"|suono\s+originale"
    r"|originalton"
    r"|оригинальный\s+звук"
    r"|untitled(?:\s+audio)?"
    r"|unknown(?:\s+(?:artist|track|song|audio))?"
    r"|none|n/?a|null"
    r")(?:\s*[-–—:|].*)?$",
    re.IGNORECASE,
)

_CATEGORY_STYLE_KEYWORDS = {
    "football": ("phonk", "trap", "brazilian", "funk", "hype", "drift", "drill", "metamorphosis", "aura"),
    "sports": ("phonk", "trap", "hype", "drill", "rock", "electronic", "anthem"),
    "combat": ("phonk", "drill", "rage", "metal", "hardstyle", "aggressive", "dark"),
    "cars": ("phonk", "drift", "synthwave", "techno", "dark", "night", "outrun"),
    "rap": ("trap", "drill", "hip hop", "rap", "dark", "aura", "808"),
    "emotional": ("piano", "slowed", "reverb", "sad", "ambient", "cinematic", "interstellar", "orchestral"),
    "cinema": ("cinematic", "orchestral", "piano", "ambient", "slowed", "dark", "synthwave"),
    "luxury": ("smooth", "ambient", "house", "slowed", "cinematic", "dark"),
}


def _online_music_enabled():
    flag = os.getenv("EDITOR_ONLINE_MUSIC", "1").strip().lower()
    return flag not in ("0", "false", "no", "off")


def _clean_song_title(raw):
    if not isinstance(raw, str):
        return ""
    text = re.sub(r"\s+", " ", raw).strip(" \t\r\n-|•·")
    # Strip trailing TikTok/IG generic boilerplate
    text = re.sub(r"\s*\((?:official\s+)?(?:audio|music\s+video|lyric\s+video|visualizer)\)\s*$", "", text, flags=re.I)
    return text.strip()


def _is_generic_audio_label(title):
    cleaned = _clean_song_title(title)
    if len(cleaned) < 3:
        return True
    if re.search(r"https?://|youtu\.be/|www\.", cleaned, re.I):
        return True
    if cleaned.count(",") >= 3 or (len(cleaned) > 75 and "," in cleaned):
        return True
    if _GENERIC_AUDIO_RE.match(cleaned):
        return True
    key = normal_name(cleaned)
    if len(key) < 3 or key.isdigit():
        return True
    if key in ("original sound", "son original", "original audio", "sound", "audio", "music", "edit"):
        return True
    if key.startswith(("original sound ", "son original ", "sonido original ", "som original ", "originalton ")):
        return True
    return False


def _format_views_short(views):
    v = float(views or 0.0)
    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}M views"
    if v >= 1_000:
        return f"{v / 1_000:.0f}K views"
    if v > 0:
        return f"{int(round(v))} views"
    return ""


def rank_trending_songs_from_edits(
    edit_dna=None,
    trends=(),
    *,
    subject="",
    category="other",
    avoid_songs=(),
    limit=6,
):
    """Extract and rank real trending songs used in top-performing TikTok/IG/YT edits.

    Aggregates song signals from ``edit_dna["top_performers"]``,
    ``edit_dna["audio_hints"]``, ``edit_dna["structure_cues"]["common_audio_trends"]``,
    and ``trends`` while filtering out generic ``"original sound"`` / ``"son original"``
    noise.

    Returns up to ``limit`` dicts:
    ``[{title, query, source_url, platforms, uses, engagement, score, reason}]``.
    """
    dna = edit_dna if isinstance(edit_dna, dict) else {}
    avoid_keys = {normal_name(x) for x in (avoid_songs or ()) if x and normal_name(x)}
    avoid_raw = {str(x).strip().casefold() for x in (avoid_songs or ()) if x}

    buckets = {}

    def _add(raw_title, *, platform=None, url=None, views=0.0, likes=0.0,
             engagement_rate=0.0, perf_score=0.0, uses=1, style_hint="", bonus_weight=0.0):
        title = _clean_song_title(raw_title)
        if _is_generic_audio_label(title):
            return
        key = normal_name(title)
        if not key or key in avoid_keys or title.casefold() in avoid_raw:
            return
        entry = buckets.get(key)
        if entry is None:
            entry = {
                "title": title,
                "key": key,
                "uses": 0,
                "views": 0.0,
                "likes": 0.0,
                "engagement": 0.0,
                "perf_sum": 0.0,
                "platforms": set(),
                "best_url": None,
                "best_url_views": -1.0,
                "styles": set(),
                "bonus": 0.0,
            }
            buckets[key] = entry
        # Prefer the cleaner / more informative casing (e.g. "Artist - Track")
        if (" - " in title and " - " not in entry["title"]) or (
            len(title) > len(entry["title"]) and len(title) <= 90
        ):
            entry["title"] = title
        entry["uses"] += max(0, int(uses))
        v = max(0.0, float(views or 0.0))
        lk = max(0.0, float(likes or 0.0))
        er = max(0.0, float(engagement_rate or 0.0))
        ps = max(0.0, float(perf_score or 0.0))
        entry["views"] += v
        entry["likes"] += lk
        entry["engagement"] += v + 12.0 * lk + (er * max(v, 1000.0))
        entry["perf_sum"] += ps
        entry["bonus"] += float(bonus_weight or 0.0)
        if style_hint:
            entry["styles"].add(str(style_hint).strip().lower())
        plat = str(platform or "").strip().lower()
        if plat in ("tiktok", "instagram", "youtube"):
            entry["platforms"].add(plat)
        if isinstance(url, str) and re.match(r"^https?://", url.strip(), re.I):
            u = url.strip()
            # Prefer highest-performing edit URL (and prefer real edit URL over generic placeholder)
            if v >= entry["best_url_views"]:
                entry["best_url"] = u
                entry["best_url_views"] = v

    # 1. Top-performing reference edits (highest fidelity: views, likes, platform, URL)
    for row in (dna.get("top_performers") or ()):
        if not isinstance(row, dict):
            continue
        song_name = row.get("song") or row.get("audio") or ""
        if not song_name:
            continue
        _add(
            song_name,
            platform=row.get("platform"),
            url=row.get("url"),
            views=row.get("views", 0),
            likes=row.get("likes", 0),
            engagement_rate=row.get("engagement_rate", 0),
            perf_score=row.get("performance_score", 0),
            uses=1,
            style_hint=row.get("inferred_style", ""),
            bonus_weight=0.35,
        )

    # 2. Structure cues common audio trends
    struct = dna.get("structure_cues") if isinstance(dna.get("structure_cues"), dict) else {}
    for item in (struct.get("common_audio_trends") or ()):
        if isinstance(item, str):
            _add(item, uses=1, bonus_weight=0.20)
        elif isinstance(item, (list, tuple)) and item:
            cnt = int(item[1]) if len(item) > 1 and isinstance(item[1], (int, float)) else 1
            _add(str(item[0]), uses=cnt, bonus_weight=0.20)
        elif isinstance(item, dict):
            _add(
                item.get("song") or item.get("title") or item.get("audio") or "",
                platform=item.get("platform"),
                url=item.get("url"),
                views=item.get("views", 0),
                uses=item.get("count") or item.get("uses") or 1,
                bonus_weight=0.25,
            )

    # 3. General audio_hints from extract_edit_dna
    for hint in (dna.get("audio_hints") or ()):
        if isinstance(hint, str):
            _add(hint, uses=1, bonus_weight=0.15)
        elif isinstance(hint, dict):
            _add(
                hint.get("song") or hint.get("title") or hint.get("audio") or "",
                platform=hint.get("platform"),
                url=hint.get("url"),
                views=hint.get("views", 0),
                uses=hint.get("count") or hint.get("uses") or 1,
                bonus_weight=0.15,
            )

    # 4. Trends from local music_db_rank / edit research
    for row in (trends or ()):
        if not isinstance(row, dict):
            continue
        song_name = row.get("title") or row.get("song") or ""
        if not song_name:
            continue
        plats = row.get("platforms") or ()
        if isinstance(plats, str):
            plats = [plats]
        uses = int(row.get("channels") or row.get("uses") or 1)
        views = float(row.get("views") or 0.0)
        culture = float(row.get("culture") or 0.0)
        newest = row.get("newest_days")
        recency_bonus = 0.25 if (isinstance(newest, (int, float)) and newest <= 30) else (
            0.12 if (isinstance(newest, (int, float)) and newest <= 90) else 0.0
        )
        if plats:
            for p_idx, p in enumerate(plats):
                _add(
                    song_name,
                    platform=p,
                    url=row.get("url") if p_idx == 0 else None,
                    views=views if p_idx == 0 else 0.0,
                    uses=uses if p_idx == 0 else 0,
                    perf_score=culture if p_idx == 0 else 0.0,
                    bonus_weight=(0.25 + recency_bonus) if p_idx == 0 else 0.0,
                )
        else:
            _add(
                song_name,
                url=row.get("url"),
                views=views,
                uses=uses,
                perf_score=culture,
                bonus_weight=0.25 + recency_bonus,
            )

    if not buckets:
        return []

    cat_key = str(category or "other").strip().lower()
    cat_words = set(_CATEGORY_STYLE_KEYWORDS.get(cat_key, ()))
    dom_style = str(dna.get("dominant_style") or dna.get("recommended_style") or "").strip().lower()
    subj_tokens = {w for w in re.findall(r"[^\W_]+", str(subject or "").casefold()) if len(w) >= 3}

    ranked = []
    for entry in buckets.values():
        uses = int(entry["uses"])
        plats = sorted(entry["platforms"])
        eng = float(entry["engagement"])
        views = float(entry["views"])

        # Frequency: strong signal for songs appearing across multiple viral edits
        freq_score = 0.65 * math.log2(1.0 + uses) + 0.18 * min(uses, 8)
        # Engagement / views: log10 scale so mega-viral edits rise without drowning multi-use trends
        eng_score = 0.28 * math.log10(1.0 + max(eng, views))
        # Multi-platform crossover bonus (TikTok + IG + YT)
        plat_score = 0.45 * max(0, len(plats) - 1) + (0.15 if plats else 0.0)
        # Category / style fit
        title_cf = entry["title"].casefold()
        fit_score = 0.0
        if any(w in title_cf for w in cat_words):
            fit_score += 0.30
        if dom_style and dom_style in entry["styles"]:
            fit_score += 0.35
        if subj_tokens and any(tok in title_cf for tok in subj_tokens):
            fit_score += 0.15
        perf_bonus = min(0.8, 0.35 * entry["perf_sum"]) + min(0.8, entry["bonus"])

        total_score = freq_score + eng_score + plat_score + fit_score + perf_bonus

        parts = [f"used in {uses} edit{'s' if uses != 1 else ''}"]
        if plats:
            parts.append("across " + "/".join(plats))
        v_str = _format_views_short(views)
        if v_str:
            parts.append(f"({v_str})")
        reason = " ".join(parts)

        title = entry["title"]
        ranked.append({
            "title": title,
            "query": f"{title} official audio",
            "source_url": entry["best_url"],
            "platforms": plats,
            "uses": uses,
            "engagement": round(eng, 2),
            "score": round(total_score, 4),
            "reason": reason,
        })

    ranked.sort(key=lambda r: (-r["score"], -r["uses"], -r["engagement"], r["title"].casefold()))
    return ranked[:max(1, int(limit))]


def _resolve_ytdlp_prefix(ytdlp_prefix=None):
    if ytdlp_prefix:
        return list(ytdlp_prefix)
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    return [sys.executable, "-m", "yt_dlp"]


def _remaining_timeout(timeout, deadline):
    t = float(timeout)
    if deadline is None:
        return max(1.0, t)
    rem = float(deadline) - time.monotonic()
    if rem <= 0.5:
        return 0.0
    return min(t, rem)


def fetch_trending_audio(
    candidate,
    cache_dir,
    *,
    ytdlp_prefix=None,
    timeout=90,
    deadline=None,
):
    """Fetch audio for a ranked trending or named song candidate, caching by digest.

    1. Checks local ``library_path(cache_root)`` via ``exact_named`` (zero download).
    2. Checks ``<cache_root>/trending_audio/<digest>.*`` cache.
    3. If ``EDITOR_ONLINE_MUSIC`` is disabled (0/false/no/off), returns ``None``.
    4. Downloads audio-only via ``yt-dlp`` (``bestaudio/ba`` -> ``.m4a``) with strict
       timeout and ``--max-filesize 25M``, verifies ``> 1024`` bytes, and atomically
       moves into the cache.
    """
    if not isinstance(candidate, dict):
        return None

    title = _clean_song_title(candidate.get("title") or "")
    source_url = candidate.get("source_url")
    if isinstance(source_url, str):
        source_url = source_url.strip()
        if not re.match(r"^https?://", source_url, re.I):
            source_url = None
    else:
        source_url = None
    query = _clean_song_title(candidate.get("query") or "") or (f"{title} official audio" if title else "")
    if not title and not source_url and not query:
        return None

    cache_root = Path(cache_dir)
    # 1. Check authorized local music-library first (zero download if already local)
    if title:
        try:
            local_hit = exact_named(library_path(cache_root), title)
            if local_hit is not None and Path(local_hit[0]).is_file():
                return Path(local_hit[0])
        except ValueError:
            return None
        except OSError:
            pass

    # 2. Check trending_audio cache by deterministic key hash
    cache_key_src = normal_name(title) or (source_url or query).casefold()
    digest = hashlib.sha256(cache_key_src.encode("utf-8")).hexdigest()[:16]
    trending_dir = cache_root / "trending_audio"
    if trending_dir.is_dir():
        for ext in (".m4a", ".mp3", ".wav", ".opus", ".ogg", ".flac", ".aac", ".aiff"):
            cached = trending_dir / f"{digest}{ext}"
            try:
                if cached.is_file() and cached.stat().st_size > 1024:
                    return cached
            except OSError:
                continue

    # 3. Respect offline opt-out (EDITOR_ONLINE_MUSIC=0/false/no/off)
    if not _online_music_enabled():
        return None
    if _remaining_timeout(timeout, deadline) <= 0.0:
        return None

    # 4. Download audio-only via yt-dlp
    trending_dir.mkdir(parents=True, exist_ok=True)
    prefix = _resolve_ytdlp_prefix(ytdlp_prefix)

    targets = []
    if source_url:
        targets.append(source_url)
    if query:
        targets.append(f"ytsearch3:{query}")

    for target in targets:
        rem = _remaining_timeout(timeout, deadline)
        if rem <= 0.0:
            return None
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"trend_{digest}_", dir=str(trending_dir)))
        try:
            out_tmpl = str(tmp_dir / "track.%(ext)s")
            cmd = [
                *prefix,
                "-f", "bestaudio/ba",
                "-x", "--audio-format", "m4a",
                "--no-playlist",
                "--max-downloads", "1",
                "--max-filesize", "25M",
                "--no-part",
                "--no-warnings",
                "-o", out_tmpl,
                target,
            ]
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=max(2.0, rem),
                check=False,
            )
            # Find any downloaded audio file (even if yt-dlp exited 101 due to --max-downloads)
            audio_files = [
                p for p in sorted(tmp_dir.iterdir())
                if p.is_file() and p.suffix.casefold() in AUDIO_EXT and p.stat().st_size > 1024
            ]
            if audio_files:
                src_file = audio_files[0]
                dest = trending_dir / f"{digest}{src_file.suffix.casefold()}"
                try:
                    os.replace(str(src_file), str(dest))
                except OSError:
                    shutil.copy2(str(src_file), str(dest))
                if dest.is_file() and dest.stat().st_size > 1024:
                    return dest
            _ = proc.returncode
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return None


def resolve_automatic_soundtrack(
    cache,
    wd,
    brief,
    motion,
    ref_bpm,
    trends,
    seconds,
    avoid,
    online,
    prepare,
    fit,
    style,
    progress,
    seed,
    *,
    exclude_ids=(),
    allow_starter_fallback=True,
    named_song=None,
    nomusic=False,
    original=False,
    style_hint=None,
    category=None,
    fallback_when_unusable=False,
    edit_dna=None,
    allow_online_trending=True,
    fetch_trending_fn=None,
    ytdlp_prefix=None,
    deadline=None,
):
    """Compare local recordings in one audition, including exact public credit matches.
    Never substitute for a named song or source-only request. A starter is a last resort.
    """
    if nomusic or original:
        return None, None
    if named_song and str(named_song).strip():
        return None, None

    fetched_items=[]
    progress=progress or (lambda *a,**k:None)
    if not (online and allow_online_trending and _online_music_enabled()):
        trends=[]
    excluded = {x for x in (exclude_ids or ()) if isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x)}

    # Prioritize the library recordings credited by independent social references.
    if online and allow_online_trending and _online_music_enabled():
        ranked_trending = rank_trending_songs_from_edits(
            edit_dna=edit_dna,
            trends=trends or (),
            subject=str(brief or ""),
            category=str(category or "other"),
            avoid_songs=avoid or (),
            limit=6,
        )
        # Filter out SEO tag spam masquerading as a song title
        _spam_re = re.compile(
            r"(?i)(?:^\s*[,;]|,.*,|\b(?:review|walkaround|interior|exterior|mansory|supersuv|"
            r"unboxing|subscribe|http|www\.|compilation|audi [rsq]+\d|bmw m\d|porsche \d)\b)"
        )
        ranked_trending = [
            c for c in ranked_trending
            if isinstance(c.get("title"), str)
            and 3 <= len(c["title"].strip(" ,.-")) <= 68
            and c["title"].count(",") < 2
            and not _spam_re.search(c["title"])
        ]
        top_candidates = ranked_trending[:4]
        if top_candidates:
            if progress:
                progress(f"Auditioning top {len(top_candidates)} trending song(s) from real social edits.")
            fetcher = fetch_trending_fn or (
                lambda cand, cdir: fetch_trending_audio(
                    cand, cdir, ytdlp_prefix=ytdlp_prefix, deadline=deadline,
                )
            )
            fetched_items = []
            seen_digests = set()
            for cand in top_candidates:
                if deadline is not None and time.monotonic() >= float(deadline):
                    break
                try:
                    path = fetcher(cand, Path(cache))
                except Cancelled:
                    raise
                except (ValueError,TypeError,KeyError,OSError,subprocess.SubprocessError):
                    path = None
                if not path:
                    continue
                path = Path(path)
                if not path.is_file():
                    continue
                try:
                    digest = fingerprint(path)
                except OSError:
                    continue
                if digest in seen_digests or digest in excluded:
                    continue
                seen_digests.add(digest)
                item = {
                    "title": cand["title"],
                    "artist": "",
                    "tags": list(cand.get("platforms") or ()),
                    "source": TRENDING_AUDIO_SOURCE,
                    "filename": path.name,
                    "path": str(path),
                    "id": digest,
                    "platforms": list(cand.get("platforms") or ()),
                    "uses": int(cand.get("uses") or 1),
                    "engagement": float(cand.get("engagement") or 0.0),
                    "trend_reason": cand.get("reason") or "",
                    "source_url": cand.get("source_url"),
                }
                fetched_items.append((path, item))

    lib_root = library_path(cache)
    originals_env = os.getenv("EDITOR_ORIGINALS_LIBRARY")
    using_originals = bool(
        not os.getenv("EDITOR_MUSIC_LIBRARY")
        and originals_env
        and lib_root == Path(originals_env)
    )
    credited_for_pool = fetched_items
    if fetched_items and using_originals:
        # When the owner has no personal music-library (only bundled originals fallback),
        # let real downloaded trending songs audition first so they win over bundled tracks.
        mus, sound = pick(
            cache, wd, brief, motion, ref_bpm, trends or [], seconds, avoid or [], online,
            prepare, fit, style, progress, seed, exclude_ids=exclude_ids,
            credited=fetched_items, library=[],
        )
        if mus is not None and sound is not None:
            segment=dict(mus,start=sound["section"],L=seconds)
            sound["vibe"]=classify_song_vibe(segment,title=sound.get("title",""),tags=sound.get("tags") or ())
            sound["generated"]=False
            plat_txt="/".join(sound.get("platforms") or ()) or "social edits"
            progress(
                f"Selected trending song: {sound['title']} "
                f"({sound.get('uses', 1)} edit(s) on {plat_txt}, "
                f"after comparing {len(sound.get('auditions') or ())} audition(s))."
            )
            return mus, sound
        credited_for_pool = ()

    rows = inventory(lib_root)
    if rows or credited_for_pool:
        mus, sound = pick(
            cache, wd, brief, motion, ref_bpm, trends or [], seconds, avoid or [], online,
            prepare, fit, style, progress, seed, exclude_ids=exclude_ids,
            credited=credited_for_pool,library=rows,
        )
        if mus is not None and sound is not None:
            segment=dict(mus,start=sound["section"],L=seconds)
            sound["vibe"]=classify_song_vibe(segment,title=sound.get("title",""),tags=sound.get("tags") or ())
            if sound["source"]==TRENDING_AUDIO_SOURCE:
                sound["generated"]=False
                plat_txt="/".join(sound.get("platforms") or ()) or "social edits"
                progress(
                    f"Selected trending song: {sound['title']} "
                    f"({sound.get('uses', 1)} edit(s) on {plat_txt}, "
                    f"after comparing {len(sound.get('auditions') or ())} audition(s))."
                )
            return mus, sound
        if rows and not fallback_when_unusable:
            return None, None

    # Priority 3 (strict last resort): Procedural starter beat
    if not allow_starter_fallback or not starter_fallback_available():
        if not rows and progress:
            progress("No authorized local soundtrack library available. No music fabricated.")
        return None, None

    from . import score

    profile=direction(str(brief or ""),float(motion or 0.5),ref_bpm,trends or [])
    starter_style = starter_style_for_brief(
        brief=brief, motion=motion, style_hint=style_hint, profile=profile, category=category,
    )
    target_bpm = None
    if isinstance(ref_bpm, (int, float)) and 65 <= ref_bpm <= 185:
        target_bpm = float(ref_bpm)
    dur = max(float(seconds), 4.0)
    mus = score.generate_starter_track(
        style_name=starter_style,
        duration_s=dur,
        bpm=target_bpm,
        seed=int(seed or 0),
    )
    vibe = classify_song_vibe(mus, title=starter_style, tags=[starter_style])
    sound = {
        "title": f"Starter Beat ({starter_style.replace('_', ' ').title()})",
        "artist": "EditorAI Studio",
        "source": STARTER_FALLBACK_LABEL,
        "id": f"starter:{starter_style}:{round(mus['bpm'])}:{int(seed or 0)}",
        "section": 0.0,
        "why": f"generated {starter_style} starter beat (drop at {mus['drop']:.1f}s)",
        "bpm": round(mus["bpm"]),
        "fit_confidence": "starter fallback",
        "generated": True,
        "style": starter_style,
        "vibe": vibe,
        "target": profile,
        "auditions": [],
    }
    if progress:
        progress(f"Using {STARTER_FALLBACK_LABEL} ({starter_style}, {sound['bpm']} BPM).")
    return mus, sound


pick_or_starter = resolve_automatic_soundtrack

