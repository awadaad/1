"""Conservative transfer of style hints and observed timing to an original edit.

Public captions nominate directions. Only admitted, measured video profiles
supply pace, a four-part rhythm and light/color evidence. No source frames,
detailed cut lists or caption text are sent to the style planner.
"""
from collections import Counter
import math
import re
from statistics import median

from . import social_web
from .acquisition import AUDIO_TAIL, words

# New subjects still get the same motion/music/measurement comparison even
# if their label doesn't occur in this vocabulary.
DOMAINS = {
    "combat": r"boxing|boxer|ufc|mma|kickboxing|martial arts|wrestling|muay thai",
    "gaming": r"gaming|esports?|gameplay|speedrun|valorant|fortnite|minecraft|counter[ -]?strike|warzone|roblox",
    "animation": r"anime|amv|manga|cosplay|animated series|animator|animation",
    "film": r"actor|actress|screenwriter|filmmaker|film scene|tv series|movie|short film|cinema",
    "travel": r"travel|tourism|tourist|vacation|hotel|resort|road trip|city break|cityscape",
    "food": r"food|cook(?:ing)?|chef|recipe|cuisine|burger|coffee|restaurant|pizza|bakery|barista|beverage",
    "beauty": r"beauty|makeup|make[ -]up|cosmetics|skin[ -]?care|salon|hair stylist",
    "architecture": r"architecture|architect|real estate|interior design|villa|apartment tour|house tour",
    "nature": r"wildlife|nature|landscape photography|safari|animal|pets?|dogs?|cats?|ocean|mountain range",
    "sports": r"tennis|volleyball|rugby|cricket|cycling|baseball|hockey|gymnastics|skating|skateboard(?:er|ers|ing|s)?|athletics|swimming|skiing|snowboard(?:ing)?|surfing",
    "documentary": r"journalism|documentary|podcast|biography|explainer|historical footage",
}
LEADS = {
    "combat": ("impact","dark_aura","sports_hype"),
    "gaming": ("velocity_flow","precision","hard_phonk"),
    "animation": ("velocity_flow","cinematic_emotional","rhythmic"),
    "film": ("cinematic_emotional","noir","archive_memory"),
    "travel": ("cinematic_emotional","rhythmic","archive_memory"),
    "food": ("kinetic_minimal","rhythmic","luxury_reveal"),
    "beauty": ("luxury_reveal","kinetic_minimal","runway"),
    "architecture": ("precision","luxury_reveal","kinetic_minimal"),
    "nature": ("cinematic_emotional","documentary","kinetic_minimal"),
    "sports": ("sports_hype","velocity_flow","cinematic_emotional"),
    "documentary": ("documentary","archive_memory","cinematic_emotional"),
}
CUES = {
    "velocity_flow": "velocity|velocities|velo|speed ramp(?:ing|s)?|twixtor|flow edit",
    "dark_aura": "aura|villain edit|dark edit",
    "hard_phonk": "phonk edit|hardstyle|aggressive edit|funk edit",
    "cinematic_emotional": "cinematic|emotional|tribute|comeback|heartbreak|legacy edit",
    "sports_hype": "hype edit|hype video|hype reel|sports hype",
    "automotive_ramp": "car cinematic|car ramp|rolling shots|rolling edit",
    "kinetic_minimal": "minimalist|minimal edit|clean edit|minimalism",
    "night_drive": "night drive|night run|night rollers|neon edit",
    "archive_memory": "nostalgia|nostalgic|throwback|retro edit|archive edit",
    "street_performance": "drill edit|street edit|cypher",
    "stage_presence": "concert edit|live edit|stage edit|performance edit",
    "lyric_story": "lyric edit|lyrics edit|kinetic typography|typography edit",
    "runway": "runway edit|fashion film|editorial edit|lookbook",
    "precision": "tech edit|precision edit|match cut(?:s)?|macro edit",
    "luxury_reveal": "luxury edit|luxury reveal|product reveal|elegant edit",
    "documentary": "documentary|docu edit|storytelling",
    "impact": "impact edit|hard cut(?:s)?|knockout edit|power edit",
    "rhythmic": "beat sync|dance edit|groove edit|sync edit|rhythmic",
    "noir": "film noir|noir edit|monochrome|black and white",
    "underground": "vhs|analog edit|underground edit|grunge|glitch edit",
}
_PATTERNS={k:re.compile(r"\b(?:"+p.replace(" ",r"\s*")+r")(?:edits?)?\b",re.I) for k,p in CUES.items()}
_WEIGHTS={"tiktok":1., "youtube":.82, "instagram":.66}
_SKIP=re.compile(r"\b(tutorial|how to|template|packs?|download|giveaway|editing tips|soundtrack only|not|no|without)\b",re.I)


def _posts(rows,subject):
    authors=set()
    seen=set()
    captions=set()
    count=Counter()
    for r in sorted(rows,key=social_web.priority):
        key=social_web.platform(r)
        if key not in _WEIGHTS or count[key]>=8:continue
        ident=str(r.get("id",""))
        channel="".join(words(r.get("channel")))
        title=AUDIO_TAIL.split(str(r.get("title",""))[:300],maxsplit=1)[0]
        tags=" ".join(x[:60] for x in (r.get("tags") or [])[:20] if isinstance(x,str))
        text=" ".join(words(title+" "+tags))
        if (not ident or not channel or channel in authors or (key,ident) in seen or
                not social_web.relevant(subject,text+" "+channel) or _SKIP.search(text)):
            continue
        signature=" ".join(words(title))
        if len(signature)>55 and signature in captions:continue
        if not re.search(r"edits?\b|\bamv\b|\bmontage\b|\baftereffects\b",text):continue
        count[key]+=1
        authors.add(channel)
        captions.add(signature)
        seen.add((key,ident))
        yield key,text


def caption_lessons(rows,subject,patterns=()):
    """Two distinct credited creators required. Never turn views or a title into pace."""
    scores=Counter()
    counts=Counter()
    categories=Counter()
    used=Counter()
    for key,text in _posts(rows,subject):
        labels=[k for k,p in _PATTERNS.items() if p.search(text)]
        if len(labels)>3:continue
        for label in labels:
            scores[label]+=_WEIGHTS[key]/len(labels)
            counts[label]+=1
        used[key]+=1
        cats={k for k,p in patterns if re.search(p,text,re.I)}
        if len(cats)==1:categories.update(cats)
    n=sum(used.values())
    top=categories.most_common(1)
    category=top[0][0] if top and top[0][1]>=max(2,.65*n) else None
    votes={k:round(min(1.,scores[k]/max(2,n*.55)),3) for k in scores if counts[k]>=2}
    return dict(creators=n,platforms=dict(used),hints=votes,category=category,
                hint_counts={k:counts[k] for k in votes})


def _number(value,lo=0.,hi=1e6):
    return type(value) in (float,int) and math.isfinite(value) and lo<=value<=hi


def _arc(values):
    if not isinstance(values,(list,tuple)) or len(values)!=4 or not all(_number(x) for x in values):
        return None
    avg=sum(values)/4
    if avg<=1e-6:return None
    return [max(-1.,min(1.,(v-avg)/avg)) for v in values]


def _aggregate(values):
    return [round(median(v),4) for v in zip(*values)] if values else None


def measured_lessons(profiles):
    """Use direct votes first. Category transfers are deliberately weaker."""
    direct=[]
    transfer=[]
    seen=set()
    for entry in profiles or ():
        if not isinstance(entry,dict):continue
        kind=entry.get("relevance","brief match")
        if kind not in ("brief match","category match") or entry.get("scene_admission"):continue
        if entry.get("mode") not in (None,"local-authorized","licensed-visual-only","curated-visual-only"):continue
        group=entry.get("source_group")
        if group and (not isinstance(group,str) or group in seen):continue
        item=entry.get("techniques",entry)
        if not isinstance(item,dict):continue
        if group:seen.add(group)
        (direct if kind=="brief match" else transfer).append(item)
    rows=direct or transfer
    if not rows:return {}
    lesson={}
    shot=[]
    motion=[]
    cuts=[]
    for item in rows:
        sufficient=("pace_shots" not in item or (_number(item.get("pace_shots"),3) and
                    _number(item.get("pace_coverage"),.5,1.)))
        if sufficient and _number(item.get("shot"),.12,6.):shot.append(item["shot"])
        if (v:=_arc(item.get("motion_arc"))) is not None:motion.append(v)
        if sufficient and (v:=_arc(item.get("cut_arc"))) is not None and sum(item["cut_arc"])>=4:
            cuts.append(v)
    if shot:
        lesson["measured_shot_s"]=round(median(shot),4)
    if cuts:
        lesson["cut_shape"]=_aggregate(cuts)
    if motion or cuts:
        curves=[v for v in (_aggregate(motion),_aggregate(cuts)) if v]
        lesson["shape"]=_aggregate(curves)
    for k,maxval in (("lum",255),("sat",255),("bw",1)):
        vals=[x[k] for x in rows if _number(x.get(k),0,maxval)]
        if vals:lesson[k]=round(median(vals),3)
    if not lesson:return {}
    agreement=1.
    if len(shot)>1:
        middle=median(shot)
        agreement=max(.25,1.-median(abs(x-middle) for x in shot)/middle)
    return dict(lesson,measurements=len(rows),scope="subject" if direct else "category",
                weight=round(min(.9,.35+.16*len(rows))*(1. if direct else .52)*agreement,3))


def match(bp,lesson):
    """Bounded tie breakers. The brief, coverage and song remain authoritative."""
    signals={}
    hint=(lesson.get("hints") or {}).get(bp["id"])
    if _number(hint,0.,1.):signals["creator_labels"]=.94*hint
    w=lesson.get("weight",0.)
    if not _number(w,.001,1.):return signals
    energy=sum(bp["arc"])/4
    if "measured_shot_s" in lesson:
        speed=min(.94,max(.27,1.1-.64*math.log1p(lesson["measured_shot_s"])))
        signals["reference"]=w*(.57-1.6*abs(energy-speed))
    if "shape" in lesson:
        shape=_arc(bp["arc"])
        error=sum(abs(a-b) for a,b in zip(shape,lesson["shape"]))/4
        signals["motion"]=w*(.5-1.4*error)
    look=bp["color_grade"]["look"]
    if lesson.get("bw",0)>.44 or lesson.get("sat",255)<28:
        signals["color"]=w*(.42 if look in ("ink","archive","steel","neutral") else -.12)
    elif "lum" in lesson and lesson["lum"]<62:
        signals["color"]=w*(.42 if look in ("ink","dark_aura","steel") else -.12)
    elif lesson.get("lum",0)>150:
        signals["color"]=w*(.35 if look in ("porcelain","film_warm","neutral") else -.1)
    return signals


def shape_blueprint(bp,lesson):
    """Transfer energy relationships rather than an edit's individual cut times."""
    strength=lesson.get("weight",0.)
    if not strength:return
    if lesson.get("shape"):
        base=sum(bp["arc"])*.25
        bp["arc"]=[round(max(.15,min(1.,(1.-.45*strength)*v+.45*strength*(base+.35*delta))),4)
                   for v,delta in zip(bp["arc"],lesson["shape"])]
    if lesson.get("cut_shape"):
        bp["beat_spacing"]=[round(1./(1.+.32*strength*delta),4) for delta in lesson["cut_shape"]]



def music_hint(lesson,category):
    """Use a clear, compatible creator consensus for automatic local auditions only."""
    from . import treatments
    labels=lesson.get("labels") or {}
    options=[]
    for key,value in labels.get("hints",{}).items():
        if key not in CUES or not _number(value,.5,1.) or labels.get("hint_counts",{}).get(key,0)<2:continue
        if category!="other" and category not in treatments.get_blueprint(key)["categories"]:continue
        options.append((value,key))
    options.sort(reverse=True)
    if not options or (len(options)>1 and options[0][0]-options[1][0]<.15):return ""
    return {"kinetic_minimal":"minimal","luxury_reveal":"luxury","precision":"precision",
            "cinematic_emotional":"emotional","archive_memory":"nostalgic","noir":"dark",
            "velocity_flow":"velocity","sports_hype":"hype","impact":"impact","hard_phonk":"phonk",
            "night_drive":"synthwave","runway":"fashion","rhythmic":"groove","dark_aura":"dark aura",
            "street_performance":"drill","underground":"hip hop","stage_presence":"flow",
            "automotive_ramp":"racing","documentary":"cinematic","lyric_story":"emotional"}.get(options[0][1],"")
