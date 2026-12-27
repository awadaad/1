"""Refine fast montages against attacks in the selected audio window."""
import numpy as np


def attacks(music, length, rate):
    """Use short-time power rises. Quiet subdivisions should lose to prominent attacks."""
    hop = round(.005 * rate)
    start = round(music['start'] * rate)
    data = music['audio'][start:start + round(length * rate)]
    n = len(data) // hop
    if n < 16:
        return []
    power = np.square(data[:n*hop].reshape(n, -1), dtype=np.float64).mean(axis=1)
    level = np.sqrt(power)
    peak = np.percentile(level, 99)
    if peak < 1e-4:
        return []
    prior = np.convolve(np.pad(level, (8, 0)), np.ones(8)/8, 'valid')[:n]
    rise = np.maximum(0, level - prior)
    events = []
    from .sections import transient_mask
    strong = np.flatnonzero((rise >= .28 * peak) & (level >= .52 * peak))
    maxima = strong[(rise[strong] >= rise[np.maximum(0, strong - 1)]) &
                    (rise[strong] > rise[np.minimum(n - 1, strong + 1)])]
    ranked = maxima[np.argsort(-rise[maxima])]
    for i in transient_mask(level, ranked, hop / rate):
        j = i
        while j > max(0,i-5) and level[j-1] > prior[i] + .25*rise[i]:
            j -= 1
        # Suppress nearby attacks on the same reported onset clock. A crest
        # can move five bins earlier; comparing crest to onset is asymmetric.
        if any(abs(j-k) < 16 for k,_ in events):
            continue
        events.append((int(j), float(min(1, rise[i]/peak))))
    return [(j*hop/rate, strength) for j,strength in sorted(events)]


def refine(cuts, strengths, events, period, protected, fps):
    """Snap close cuts, preserve intentional holds, split long active gaps at most once."""
    if not events:
        return cuts, strengths
    radius = min(.105, .22*period)
    minimum = max(4/fps, min(.25, .48*period))
    boundaries = list(cuts)
    weights = list(strengths)
    for i, t in enumerate(cuts[1:-1],1):
        if t <= protected or min(t-cuts[i-1],cuts[i+1]-t) < minimum:
            continue
        nearby = [(g-.35*abs(x-t)/radius,x,g) for x,g in events if abs(x-t)<=radius]
        if nearby:
            _, x, g = max(nearby)
            snapped = round(x*fps)/fps
            if boundaries[i-1]+minimum <= snapped <= cuts[i+1]-minimum:
                boundaries[i] = snapped
                weights[i] = max(weights[i],g)
    out, scores = [], []
    for i,(a,b) in enumerate(zip(boundaries,boundaries[1:])):
        out.append(a)
        scores.append(weights[i])
        if a < protected or b-a < 1.8*period or b-a > 3.2*period:
            continue
        gap = max(minimum,.65*period)
        choices = [(g-.2*abs((x-a)/(b-a)-.5),x,g) for x,g in events
                   if g>=.60 and a+gap<=x<=b-gap]
        if choices:
            _, x, g = max(choices)
            snapped = round(x*fps)/fps
            if min(snapped-a,b-snapped)>=minimum:
                out.append(snapped)
                scores.append(g)
    return out+[cuts[-1]], scores


def opening_bonus(frames, following):
    """Reward sustained readable detail and early movement, avoid a near-duplicate cut."""
    if any(f is None for f in frames):
        return 0.
    seq = np.asarray(frames,dtype=float)
    contrast = np.clip(seq.std((1,2))/50,0,1)
    exposed = ((seq>12)&(seq<245)).mean((1,2))
    detail = np.abs(np.diff(seq,axis=2)).mean((1,2))
    clarity = np.minimum(1,detail/24)*contrast*exposed
    change = np.abs(np.diff(seq,axis=0)).mean((1,2))
    motion = np.clip(change/18,0,1)*np.clip((85-change)/35,0,1)
    duplicate = following is not None and np.abs(seq[-1]-following).mean()<9
    return float(.55*clarity.min()+.32*motion.mean()-.45*duplicate)


def clean_joins(plan, events, fps):
    """Keep a clear stretch of picture between transitions. Clear both halves together."""
    previous = False
    last_flash = -float('inf')
    for a,b in zip(plan,plan[1:]):
        if any(p.get('card') or p.get('dialogue') or p.get('tmpl') for p in (a,b)):
            previous = False
            continue
        kind = b.get('tin')
        strength = max((g for t,g in events if abs(t-b['t0'])<=1/fps), default=0.)
        aligned = strength>0
        redundant = kind=='flash' and (b['t0']-last_flash < 1.6 or strength < .55)
        if kind in ('whip','zoom','blur','spin','dip','flash') and not b.get('is_drop') and (
                min(a['dur'],b['dur']) < .36 or previous and a['dur']<.62 or not aligned or redundant):
            b['tin'] = a['tout'] = None
            if b.get('sfx') == 'whoosh':
                b['sfx'] = None
            if kind=='flash':
                b['flash'] = False
        previous = bool(b.get('tin'))
        if b.get('tin')=='flash':
            b['flash'] = False  # never stack two exposure effects at one join
            last_flash = b['t0']
            b['flash_mix'] = .32+.17*strength
        if previous:
            width = min(.11, .23*min(a['dur'],b['dur']))
            a['tr_out'] = b['tr_in'] = width


_PRESETS = {"hard": "velocity", "velocity": "velocity", "smooth": "cinematic",
            "sad": "cinematic", "emotional": "cinematic", "cinematic": "cinematic",
            "aura": "aura"}


def parse_brief(text):
    """Parse style phrases after isolating song titles and quoted hooks."""
    import re
    options = {}
    blocked = set()
    word = r"(?:dark|cinematic|aura|hard|smooth|sad|emotional|velocity)"
    phrase = rf"{word}(?:\s+(?:and\s+)?{word})*"
    negative = r"(?:no|without|not|zonder)"

    def style(m):
        words = [w for w in m[2].lower().split() if w != 'and']
        if m[1]:
            for w in words:
                if w == 'aura':
                    options['no_glow'] = True
                if w in _PRESETS:
                    blocked.add(_PRESETS[w])
            if 'dark' in words:
                options['dark_grade'] = False
            return ' '
        if 'dark' in words:
            options['dark_grade'] = True
        if 'cinematic' in words:
            options['cinematic'] = True
        primary = next((w for w in reversed(words) if w not in ('dark', 'cinematic')), 'cinematic')
        if _PRESETS[primary] not in blocked:
            options.update(intent='hard' if primary == 'velocity' else primary, mode='montage')
        return ' '

    def effect(m):
        if m[1].lower() in ('aura', 'glow'):
            options['no_glow'] = True
            if m[1].lower() == 'aura':
                blocked.add('aura')
        else:
            options['no_flash'] = True
        return ' '

    text = re.sub(rf"(?i)(?<!\S)(?:({negative})\s+)?({phrase})\s+edit\b[,.!?]*", style, text)
    text = re.sub(rf"(?i)(?<!\S){negative}\s+(aura|glow|flash(?:es|ing)?|strobes?|"
                  r"strobing|flicker(?:ing)?)\b[,.!?]*", effect, text)
    if blocked:
        options['excluded_presets'] = sorted(blocked)
        if requested_preset(options) in blocked:
            options.pop('intent')
    text = re.sub(r"(?i)(?<!\S)edit[,.!?]*(?=\s|$)", " ", text)
    return text.strip(" ,"), options


def creative_intent(text):
    subject, options = parse_brief(text)
    return subject, options.get("intent", "")


def requested_preset(options):
    return _PRESETS.get(options.get("intent"))


def constrain_effects(plan, style):
    """Remove generated effects again on retries and template renders."""
    for shot in plan:
        if style.get('no_glow'):
            shot['aura'] = False
        if style.get('no_flash'):
            shot['flash'] = False
            for key in ('tin', 'tout'):
                if shot.get(key) in ('flash', 'dip'):
                    shot[key] = 'hard'
            shot['hits'] = [h for h in shot.get('hits', ())
                            if h[1] not in ('exposure', 'black', 'strobe', 'glitch', 'look')]


def moment_bias(features, intent, role):
    """Bounded preferences among eligible shots, using existing analysis only."""
    if not features or not intent:
        return 0.
    motion = min(1., features["mot"])
    detail = min(1., features["detail"])
    still = 1 - motion
    face = features["face"]
    if intent == "aura":
        # Favor a readable portrait or a clear silhouette at the reveal.
        return (.85 if role in ("reaction", "payoff") else .28) * (
            .55 * face + .30 * detail + .15 * still)
    if intent in ("sad", "emotional"):
        return .65 * still * (.4 * detail + .6 * face)
    if intent == "hard":
        return .7 * motion * (features["peak"] if role == "payoff" else .45)
    if intent == "smooth":
        return .45 * detail / (1 + abs(features["rise"]) + abs(features["fall"]))
    if intent in ("velocity_flow",):
        return (.80 if role == "payoff" else .42) * (.60 * motion + .40 * detail)
    if intent in ("dark_aura",):
        return (.85 if role in ("reaction", "payoff") else .32) * (.55 * face + .30 * detail + .15 * still)
    if intent in ("hard_phonk", "phonk"):
        return (.85 if role == "payoff" else .50) * motion * max(.45, features.get("peak", .0))
    if intent in ("cinematic_emotional",):
        return .65 * still * (.45 * detail + .55 * face)
    if intent in ("sports_hype", "sports"):
        surge = max(0., features.get("surge", 0.))
        return (.90 if role == "payoff" else .40) * (.50 * motion * max(.4, features.get("peak", 0.)) + .35 * surge + .15 * detail)
    if intent in ("automotive_ramp", "car"):
        return (.75 if role in ("payoff", "breathe") else .45) * (.55 * detail + .45 * motion)
    if intent in ("kinetic_minimal", "minimal"):
        return .55 * detail * (.60 * still + .40 * face)
    return 0.


def rhythm_report(cuts,fps=30):
    durations=np.diff(np.asarray(cuts,float))
    if not len(durations):return dict(shots=0,dominant_ratio=0.,max_uniform_run=0)
    # Group near-identical frame lengths rather than gaming hundredth-seconds.
    step=max(1.,round(.07*fps))
    groups=np.rint(durations*fps/step).astype(int)
    _,counts=np.unique(groups,return_counts=True)
    longest=run=1
    for a,b in zip(durations[:-1],durations[1:]):
        run=run+1 if abs(a-b)<=max(2/fps,.12*min(a,b)) else 1
        longest=max(run,longest)
    return dict(shots=len(durations),dominant_ratio=round(float(counts.max()/len(durations)),3),
                max_uniform_run=longest)


def anticipation_pickup(cuts,strengths,music,length,protected=0.,fps=30,attacks=()):
    """Breathe into an observed hit without erasing another real hit/phrase.

    This is the one optional early pickup, not a new beat detector. Only
    actual kick/snare observations on the selected source clock or the
    separately measured excerpt attacks authorize it. A generated grid's
    strength, a bar label, or a proposed vocal cue cannot prove a payoff.
    No cut is retimed and no source excerpt is relocated.
    """
    if len(cuts)<=5 or len(strengths)!=len(cuts)-1 or not music or music.get("_unmetered_excerpt"):
        return cuts,strengths
    try:
        from .timing import cut_accent_strengths
        start=float(music["start"]);period=float(music["period"])
        if not (np.isfinite([start,period,length,protected,fps]).all()
                and start>=0 and period>0 and length>0 and fps>0
                and np.isfinite(cuts).all() and np.all(np.diff(cuts)>0)):
            return cuts,strengths
        # Reuse the final-render frame-clock and full-track RMS validation.
        # Do not let beat tracker weights alone authorize an extra creative
        # hold. Do protect a prior strong beat whose exact source pair exists.
        percussion_only=dict(music,beats=[])
        payoff=cut_accent_strengths(percussion_only,cuts[:-1],fps,attacks)
        prior=(cut_accent_strengths(music,cuts[:-1],fps,attacks)
               if music.get("beats_abs") is not None and music.get("strength_abs") is not None else payoff)
        section_rows=[(float(a),float(b),label) for a,b,label in (music.get("sections") or ())]
        phrases=music.get("phrases")
        boundaries=[float(t) for t in (phrases if phrases is not None else ())]
        boundaries.extend(t for a,b,_ in section_rows for t in (a,b))
        if music.get("drop") is not None:
            boundaries.append(float(music["drop"]))
        if not np.isfinite(boundaries).all():
            return cuts,strengths
    except (TypeError,ValueError,KeyError,AttributeError,OverflowError):
        return cuts,strengths
    edge_tol=max(1/fps+1e-9,.10*period)
    choices=[]
    for i in range(2,len(cuts)-2):
        a,b,c=cuts[i-2:i+1]
        if not (b>protected and c<=length*.65 and c-a<=1.8):
            continue
        # A pickup must not hold across a distinct existing phrase/section
        # boundary or slow an already measured build. End AT a payoff edge
        # without removing that edge itself.
        if (any(abs(b-t)<=edge_tol or a+edge_tol<t<c-edge_tol for t in boundaries)
                or any(label=="build" and lo<=b<hi for lo,hi,label in section_rows)):
            continue
        before,after=prior[i-1],payoff[i]
        if before>=.5 or after<.5:
            continue
        choices.append((after-.2*before,-i,i-1))
    if not choices:
        return cuts,strengths
    removed=max(choices)[2]
    return ([x for i,x in enumerate(cuts) if i!=removed],
            [g for i,g in enumerate(strengths) if i!=removed])


def shape_rhythm(cuts,strengths,period,sections=(),phrases=(),drop=None,protected=0.,fps=30):
    """Create contrast in mechanically uniform runs without inventing cuts.

    Retain the real accent timings and all protected section/phrase boundaries.
    Do not slow a musical build or erase an especially strong individual accent.
    """
    cuts=list(cuts);strengths=list(strengths)
    before=rhythm_report(cuts,fps)
    audit=dict(before=before,after=before,holds=[])
    if len(cuts)<7 or before["dominant_ratio"]<.65 or before["max_uniform_run"]<4 or not period:
        return cuts,strengths,audit
    d=np.diff(cuts)
    sec=list(sections or ())
    def at(t):
        return next((label for a,b,label in sec if a<=t<b),"mid")
    edges=[float(t) for a,b,_ in sec for t in (a,b)]
    protected_times=edges+[float(x) for x in phrases if x is not None]
    if drop is not None:protected_times.append(float(drop))
    tol=max(1/fps,.10*period)
    choices=[]
    def strength(i):
        return float(strengths[i]) if i<len(strengths) else 0.
    for i in range(2,len(cuts)-2):
        a,b,c=cuts[i-1:i+2]
        if a<protected+tol or any(abs(b-t)<=tol for t in protected_times):
            continue
        if at(a+tol)!=at(c-tol) or at(b)=="build":
            continue
        if any(a+tol<t<c-tol for t in protected_times):
            continue
        if abs(d[i-1]-d[i])>max(2/fps,.13*period) or min(d[i-1],d[i])>.95:
            continue
        limit=1.3 if at(b) in ("high","drop") else 1.9
        if c-a>limit+.02:
            continue
        if strength(i)>max(strength(i-1),strength(i+1))+.18:
            continue
        run=2
        for direction in (-1,1):
            k=i-2 if direction<0 else i+1
            while 0<=k<len(d) and abs(d[k]-d[i])<=max(2/fps,.13*period):
                run+=1;k+=direction
        if run<4:
            continue
        pos=(b-cuts[0])/max(.01,cuts[-1]-cuts[0])
        score=(strength(i+1)-strength(i))+.15*(1-abs(pos-.55))+.05*(at(b)=="breakdown")
        choices.append((score,i))
    removed=[]
    budget=min(4,max(1,int(len(d)*.18)))
    for _,i in sorted(choices,reverse=True):
        if any(abs(i-k)<3 for k in removed):continue
        removed.append(i)
        audit["holds"].append(dict(removed_cut_s=round(cuts[i],4),start_s=round(cuts[i-1],4),
                                   end_s=round(cuts[i+1],4),reason="contrast in uniform beat-cut run"))
        if len(removed)>=budget:break
    if not removed:return cuts,strengths,audit
    new=[t for i,t in enumerate(cuts) if i not in removed]
    weights=[g for i,g in enumerate(strengths) if i not in removed]
    after=rhythm_report(new,fps)
    if after["dominant_ratio"]>=before["dominant_ratio"]:
        return cuts,strengths,dict(before=before,after=before,holds=[])
    audit["after"]=after
    return new,weights,audit


def corrections(history, note):
    """Keep only recognized corrections from the last eight ratings."""
    vocabulary = {"too fast":"slow", "slower":"slow", "too slow":"fast", "faster":"fast",
                  "too many flashes":"no_flash", "no flashes":"no_flash", "less flashing":"no_flash",
                  "too much glow":"no_glow", "no glow":"no_glow"}
    return (history + [vocabulary.get(note.casefold().strip().rstrip(".!"), "")])[-8:]


def learned_defaults(history):
    votes = history[-8:]
    result = {k:True for k in ("no_flash","no_glow") if votes.count(k)>=2}
    diff = votes.count("fast") - votes.count("slow")
    if abs(diff)>=2:
        result["pace"] = "fast" if diff>0 else "slow"
    return result


def apply_defaults(opts, prefs):
    if any(opts.get(k) for k in ("ref_style","style_profile","template")):
        return {}
    applied = {}
    learned = prefs.get("learned_defaults") or {}
    if (opts.get("pace") in (None,"auto") and not opts.get("preset") and not opts.get("intent")
            and learned.get("pace") in ("slow","fast")):
        applied["pace"] = learned["pace"]
    requested = {"no_flash":opts.get("flicker"),
                 "no_glow":opts.get("aura_on") or opts.get("intent")=="aura"}
    for k in ("no_flash","no_glow"):
        if (learned.get(k) is True and k not in opts and not requested[k]
                and k[3:] not in (opts.get("_music_brief") or "").lower()):
            applied[k] = True
    opts.update(applied)
    return applied


def payoffs(energy, threshold, drop):
    """Reserve the musical drop before spacing secondary climaxes."""
    n = len(energy)
    if not n:
        return []
    chosen = [drop] if drop is not None else []
    if np.ptp(energy) < 1e-5:
        return chosen or [round((n-1)*.7)]
    for i in sorted(range(n), key=lambda k:-energy[k]):
        if energy[i]<threshold:
            break
        if all(abs(i-j)>=3 for j in chosen):
            chosen.append(i)
    return sorted(chosen)


def parse_style_cues(text):
    """Extend parse_brief with modern viral archetype cues while keeping parse_brief intact."""
    import re
    from .edit_styles import resolve_archetype_name
    subject, options = parse_brief(text)
    raw = re.split(r"(?i)(?<!\S)song\s*:", str(text or ""), maxsplit=1)[0]
    neg_re = r"(?i)\b(?:no|without|not|avoid|skip|never|zonder)\s+(?:a\s+|an\s+|any\s+)?"
    keywords = (
        "velocity_flow", "dark_aura", "hard_phonk", "cinematic_emotional",
        "sports_hype", "automotive_ramp", "kinetic_minimal",
        "phonk", "sports", "football", "basketball", "mma",
        "automotive", "car", "minimal", "luxury", "drift",
    )
    excluded = set(options.get("excluded_presets") or ())
    for kw in keywords:
        if re.search(rf"{neg_re}{re.escape(kw)}\b", raw):
            resolved = resolve_archetype_name(kw)
            if resolved:
                excluded.add(resolved)
    if excluded:
        options["excluded_presets"] = sorted(excluded)
    stripped = re.sub(rf"{neg_re}[\w-]+(?:\s+[\w-]+)?", " ", raw)
    for kw in keywords:
        if re.search(rf"(?i)\b{re.escape(kw)}\b", stripped):
            resolved = resolve_archetype_name(kw)
            if resolved and resolved not in excluded:
                options.setdefault("blueprint_hint", resolved)
                break
    return subject, options


def build_drop_cascade(cuts, strengths, drop_t, period, blueprint=None, duration=None, fps=60, events=()):
    """Insert readable, intentional beat-subdivision cuts right after drop_t for high-energy styles.

    Snaps added cascade cuts to real audio attacks when nearby, enforces a
    readable minimum shot duration (>= 0.24s for normal half-beat cascades,
    >= 0.20s only for explicit 1/4-beat subdivisions on slow tracks) so 60fps
    GPU whip/zoom transitions never truncate into choppy micro-blips, caps
    added cuts so cascades stay tight, and leaves cuts before drop_t untouched.
    """
    cuts = [float(c) for c in cuts]
    strengths = [float(g) for g in strengths]
    if len(cuts) < 3 or len(strengths) != len(cuts) - 1 or not period or period <= 0 or fps <= 0:
        return cuts, strengths
    if drop_t is None or not np.isfinite(drop_t) or drop_t <= cuts[0] or drop_t >= cuts[-1]:
        return cuts, strengths

    bs = (blueprint or {}).get("beat_structure") or {}
    cascade_beats = min(5, int(bs.get("cascade_beats", 4)))
    subdiv = bs.get("cascade_subdivision", 0.5)
    if cascade_beats <= 0 or not subdiv or subdiv <= 0:
        return cuts, strengths

    period_f = float(period)
    subdiv_f = float(subdiv)
    # Normal half-beat cascades enforce >= 0.24s (cleanly readable over 0.24s GPU
    # whip/zoom transitions). Explicit 1/4-beat on slow tracks allows >= 0.20s.
    if subdiv_f <= 0.25 and 0.25 * period_f >= 0.20:
        min_gap = max(4.0 / fps, 0.20)
    else:
        min_gap = max(4.0 / fps, 0.24, min(0.32, 0.48 * period_f))

    step = period_f * subdiv_f
    if step < min_gap:
        half_beat = period_f * 0.5
        step = half_beat if half_beat >= min_gap else max(min_gap, period_f)

    total_end = float(duration) if duration is not None and np.isfinite(duration) else cuts[-1]
    window_end = min(total_end - min_gap, cuts[-1] - min_gap, float(drop_t) + cascade_beats * period_f)
    if window_end <= drop_t + min_gap:
        return cuts, strengths

    # Build grid of candidate cascade cut timestamps after drop_t
    snap_rad = min(0.055, 0.30 * step)
    valid_events = [(float(t), float(g)) for t, g in (events or ()) if np.isfinite(t) and np.isfinite(g)]
    targets = []
    t = float(drop_t) + step
    while t <= window_end + 1e-6:
        grid_snapped = round(t * fps) / fps
        cand = t
        strength = 0.72
        nearby = [(g - 0.4 * abs(et - t) / max(1e-6, snap_rad), et, g)
                  for et, g in valid_events if abs(et - t) <= snap_rad]
        if nearby:
            _, et, g = max(nearby)
            cand = et
            strength = max(strength, min(1.0, g))
        snapped = round(cand * fps) / fps
        if drop_t + min_gap <= snapped <= window_end:
            targets.append((snapped, grid_snapped, strength))
        elif drop_t + min_gap <= grid_snapped <= window_end:
            targets.append((grid_snapped, grid_snapped, 0.72))
        t += step

    if not targets:
        return cuts, strengths

    # Merge new cascade cuts without violating min_gap or spamming micro-blips
    max_added = max(2, min(5, cascade_beats))
    merged = list(zip(cuts[:-1], strengths))
    existing_times = list(cuts)
    added = 0
    for snapped, grid_snapped, g in targets:
        if added >= max_added:
            break
        chosen_t = None
        if all(abs(snapped - ct) >= min_gap - 1e-6 for ct in existing_times):
            chosen_t = snapped
        elif (drop_t + min_gap <= grid_snapped <= window_end
              and all(abs(grid_snapped - ct) >= min_gap - 1e-6 for ct in existing_times)):
            chosen_t = grid_snapped
            g = 0.72
        if chosen_t is None:
            continue
        merged.append((chosen_t, g))
        existing_times.append(chosen_t)
        added += 1

    merged.sort(key=lambda pair: pair[0])
    new_cuts = [pair[0] for pair in merged] + [cuts[-1]]
    new_strengths = [pair[1] for pair in merged]
    return new_cuts, new_strengths


def apply_contrast_holds(cuts, strengths, period, drop_t=None, blueprint=None,
                         sections=(), phrases=(), protected=0., fps=60):
    """Shape rhythmic contrast: anticipation hold before drop, protected cascade, breathe hold after.

    Never erases drop_t, phrases, section boundaries, or post-drop cascade micro-cuts.
    """
    cuts = [float(c) for c in cuts]
    strengths = [float(g) for g in strengths]
    before = rhythm_report(cuts, fps)
    audit = dict(before=before, after=before, holds=[], anticipation_hold=None, breathe_hold=None)
    if len(cuts) < 6 or len(strengths) != len(cuts) - 1 or not period or period <= 0 or fps <= 0:
        return cuts, strengths, audit

    bs = (blueprint or {}).get("beat_structure") or {}
    cascade_beats = int(bs.get("cascade_beats", 4))
    antic_beats = float(bs.get("anticipation_hold_beats", 1.5))
    want_breathe = bool(bs.get("breathe_after_cascade", True))

    tol = max(1.0 / fps, 0.10 * period)
    sec_edges = [float(t) for a, b, _ in (sections or ()) for t in (a, b)]
    protected_times = set(sec_edges + [float(x) for x in (phrases or ()) if x is not None])
    if drop_t is not None and np.isfinite(drop_t):
        protected_times.add(float(drop_t))

    cascade_lo = float(drop_t) if (drop_t is not None and np.isfinite(drop_t) and cascade_beats > 0) else -1.0
    cascade_hi = (cascade_lo + cascade_beats * period) if cascade_lo >= 0 else -1.0

    def is_protected(idx):
        t = cuts[idx]
        if idx <= 0 or idx >= len(cuts) - 1 or t <= protected + tol:
            return True
        if any(abs(t - pt) <= tol for pt in protected_times):
            return True
        if cascade_lo >= 0 and cascade_lo - tol <= t <= cascade_hi + tol:
            return True
        return False

    removed = set()

    # 1. Pre-drop anticipation hold: merge two short beats immediately before drop_t
    if drop_t is not None and np.isfinite(drop_t) and antic_beats >= 1.25:
        drop_idx = min(range(1, len(cuts) - 1), key=lambda i: abs(cuts[i] - drop_t))
        if abs(cuts[drop_idx] - drop_t) <= max(0.15, 0.4 * period) and drop_idx >= 2:
            cand = drop_idx - 1
            if not is_protected(cand):
                merged_dur = cuts[drop_idx] - cuts[cand - 1]
                if merged_dur <= max(1.85, (antic_beats + 0.75) * period) and strengths[cand] < 0.85:
                    removed.add(cand)
                    audit["anticipation_hold"] = dict(
                        removed_cut_s=round(cuts[cand], 4),
                        start_s=round(cuts[cand - 1], 4),
                        end_s=round(cuts[drop_idx], 4),
                    )
                    audit["holds"].append(dict(
                        removed_cut_s=round(cuts[cand], 4),
                        start_s=round(cuts[cand - 1], 4),
                        end_s=round(cuts[drop_idx], 4),
                        reason="pre-drop anticipation hold",
                    ))

    # 2. Post-cascade breathe hold: create one deliberate long contrast hold right after cascade ends
    if want_breathe and cascade_hi > 0:
        post_candidates = [
            i for i in range(2, len(cuts) - 2)
            if cuts[i] > cascade_hi + tol and i not in removed and not is_protected(i)
            and (cuts[i + 1] - cuts[i - 1]) <= max(1.9, 3.2 * period)
            and strengths[i] < 0.85
        ]
        if post_candidates:
            pick = min(post_candidates, key=lambda i: (cuts[i] - cascade_hi, strengths[i]))
            removed.add(pick)
            audit["breathe_hold"] = dict(
                removed_cut_s=round(cuts[pick], 4),
                start_s=round(cuts[pick - 1], 4),
                end_s=round(cuts[pick + 1], 4),
            )
            audit["holds"].append(dict(
                removed_cut_s=round(cuts[pick], 4),
                start_s=round(cuts[pick - 1], 4),
                end_s=round(cuts[pick + 1], 4),
                reason="post-cascade breathe hold",
            ))

    if removed:
        cuts = [t for i, t in enumerate(cuts) if i not in removed]
        strengths = [g for i, g in enumerate(strengths) if i not in removed]

    # 3. Run general uniform-run contrast shaping, protecting cascade timestamps too
    extra_phrases = list(phrases or ())
    if cascade_lo >= 0:
        extra_phrases.extend(t for t in cuts if cascade_lo - tol <= t <= cascade_hi + tol)
    cuts, strengths, sr_audit = shape_rhythm(
        cuts, strengths, period, sections=sections, phrases=extra_phrases,
        drop=drop_t, protected=protected, fps=fps,
    )
    audit["holds"].extend(sr_audit.get("holds") or ())
    audit["after"] = rhythm_report(cuts, fps)
    return cuts, strengths, audit
