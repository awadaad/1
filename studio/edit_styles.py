"""Creative treatments. Measurements inform the plan, never the truth of a claim."""
import math
import re
from collections import Counter
import numpy as np

# Legacy world, look, movement, clean joint fraction, eligible subject worlds,
# four target energy levels, editor vocabulary, transition.
STYLES={
 'velocity_flow':('velocity','steel','float',.78,'football basketball dance car',(.65,.82,.92,.6),'velocity smooth flow fluid dribble','whip'),
 'dark_aura':('aura','dark_aura','brake',.81,'football basketball gym performance',(.32,.54,.91,.44),'dark aura villain intimidating dominance','zoom_through'),
 'hard_phonk':('phonkfootball','electric','whip',.68,'football gym car',(.5,.96,.78,.9),'phonk hard aggressive bass','whip'),
 'cinematic_emotional':('cinematic','film_warm','float',.90,'other performance football basketball',(.25,.43,.84,.52),'cinematic emotional legacy comeback tribute sad inspiring','dissolve'),
 'sports_hype':('basketball','field','rush',.76,'football basketball gym',(.78,.5,1.,.72),'sports hype training win dunk goal','zoom_through'),
 'automotive_ramp':('car','steel','rush',.78,'car',(.38,.66,.97,.45),'car speed racing engine acceleration rolling','whip'),
 'kinetic_minimal':('montage','porcelain','linear',.94,'technology product fashion',(.41,.5,.68,.38),'minimal clean product design luxury watch quiet','cut'),
 'night_drive':('car','dark_aura','ease_in',.85,'car',(.46,.71,.85,.56),'night neon underground tunnel nocturnal','flow_dissolve'),
 'archive_memory':('cinematic','archive','linear',.92,'performance other football',(.49,.28,.66,.5),'vintage nostalgic memories retro archival throwback childhood','dissolve'),
 'street_performance':('drill','steel','whip',.78,'rap drill',(.74,.97,.48,.9),'drill rap street cypher rapper','whip'),
 'stage_presence':('montage','electric','ease_out',.86,'performance rap',(.52,.63,.89,.73),'stage microphone artist concert singer performance','zoom_through'),
 'lyric_story':('lyric','ink','linear',.94,'performance rap',(.32,.61,.7,.41),'lyric lyrics spoken quote','dissolve'),
 'runway':('montage','ink','ease_in',.9,'fashion',(.6,.78,.54,.72),'runway editorial fashion couture streetwear monochrome','cut'),
 'precision':('montage','steel','linear',.91,'technology product car',(.35,.52,.76,.38),'tech precision phone gaming pc hardware lens engineering','cut'),
 'luxury_reveal':('cinematic','porcelain','float',.93,'fashion product car',(.27,.39,.61,.32),'perfume premium luxury elegant jewelry watch fragrance','dissolve'),
 'documentary':('cinematic','neutral','linear',.98,'other',(.46,.34,.64,.41),'interview documentary story biography factual','cut'),
 'impact':('gym','steel','rush',.78,'gym basketball',(.62,.85,.54,.96),'strength workout lifting boxing powerful impact','zoom_through'),
 'rhythmic':('montage','field','ease_in',.85,'dance performance football',(.65,.73,.8,.68),'dance playful rhythmic groove skills funk joyful','cut'),
 'noir':('darkrap','ink','linear',.92,'rap other',(.25,.4,.7,.41),'noir shadow monochrome suspense','dissolve'),
 'underground':('underground','archive','brake',.86,'rap drill',(.57,.7,.56,.83),'underground vhs analog grain','cut'),
}
def _key(text):
    return re.sub('[^a-z0-9]','',str(text).lower())

ALIASES={_key(k):k for k in STYLES}
ALIASES.update(velocity='velocity_flow',aura='dark_aura',phonk='hard_phonk',cinematic='cinematic_emotional',
               car='automotive_ramp',minimal='kinetic_minimal',luxury='luxury_reveal',sports='sports_hype',
               drill='street_performance',lyric='lyric_story',nostalgic='archive_memory',gym='impact',
               darkrap='noir',basketball='sports_hype',fashion='runway',tech='precision')

def resolve_archetype_name(value):
    return ALIASES.get(_key(value))

def get_blueprint(name):
    key=resolve_archetype_name(name) or 'rhythmic'
    legacy,grade,curve,clean,worlds,arc,words,transition=STYLES[key]
    return dict(id=key,style_label=key.replace('_',' ').title(),legacy_preset=legacy,
                color_grade={'look':grade},curve=curve,clean_cut_ratio=clean,categories=worlds.split(),
                arc=list(arc),keywords=words.split(),transition=transition,
                typography=dict(title_style='impact' if clean<.84 else 'editorial'))

def explain_style_decision(bp):
    return f"{bp['style_label']} · {bp['color_grade']['look'].replace('_',' ')} · {bp['clean_cut_ratio']:.0%} clean cuts"

def rank_treatments(category,subject,brief,vibe,summary,blocked,preferences,explicit=None,selected=None,
                    reference=None,desired=None):
    """Shortlist distinct feasible directions. Never accept generated style code."""
    song=vibe or {}
    mood=song.get('mood')
    motion=min(1.,max(0.,float(summary.get('avg_motion') or 0.)/6))
    arc=song.get('arc')
    tokens=set(re.findall(r"\w+",re.split(r'(?i)\b(?:song|audio|music)\s*[:=]',brief)[0].lower().replace('_',' ')))
    subject_words=set(re.findall(r'\w+',subject.casefold()))
    lock=resolve_archetype_name(explicit)
    ranked=[]
    for key in STYLES:
        bp=get_blueprint(key)
        legacy=bp['legacy_preset']
        if key in blocked or legacy in blocked or (lock and key!=lock):
            continue
        if key=='lyric_story' and not lock and not tokens.intersection(('lyric','lyrics')):
            continue
        if key in ('sports_hype','impact','street_performance','automotive_ramp','night_drive','hard_phonk') and not lock and category not in bp['categories'] and not tokens.intersection(bp['keywords']):
            continue
        signals={}
        if category in bp['categories']: signals['category']=.95
        if selected==legacy: signals['preset']=.72
        if tokens.intersection(bp['keywords']): signals['brief']=2.05
        if subject_words.intersection(bp['keywords']): signals['subject']=1.45
        if (reference or {}).get('measured_shot_s'):
            signals['reference']=.35*(1.-abs(min(reference['measured_shot_s']/2.,1.)-(bp['clean_cut_ratio']-.65)*2.6))
        if arc is not None and len(arc)==4:
            signals['song']=1.8-4.1*float(np.mean(np.abs(np.subtract(arc,bp['arc']))))
        if desired:
            signals['direction']=.9-2.6*float(np.mean(np.abs(np.subtract(desired,bp['arc']))))
        energy=np.mean(bp['arc'])
        signals['movement']=float(.65-abs(motion-energy))
        if mood in ('calm','aggressive'):
            signals['mood']=float(.8-abs(energy-(.3 if mood=='calm' else .9))*2)
        prior=preferences.get(key,())
        if prior: signals['rating']=float(sum(v-3 for v in prior)/(len(prior)+5))
        score=sum(signals.values())
        if math.isfinite(score):
            ranked.append(dict(key=key,score=round(score,4),signals={k:round(v,3) for k,v in signals.items()}))
    return sorted(ranked,key=lambda r:-r['score'])

def plan_arc_beats(cuts,strengths,length,drop,bp,*,phrases=(),sections=(),song_vibe=None):
    arc=bp['arc']
    if (song_vibe or {}).get('measured') and len(song_vibe.get('arc',[]))==4:
        arc=np.add(np.multiply(arc,.58),np.multiply(song_vibe['arc'],.42))
    impact=min(range(len(cuts)-1),key=lambda i:abs(cuts[i]-drop)) if drop and len(cuts)>1 else None
    slots=[]
    for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
        q=(a+b)/max(.001,2*length)
        energy=float(np.interp(q,[.125,.375,.625,.875],arc))
        strength=float(strengths[i]) if i<len(strengths) else .3
        role=('hook' if i==0 else 'release' if i==len(cuts)-2 else 'payoff' if i==impact
              else 'setup' if impact and i==impact-1 else 'drive' if energy>.6 else 'breathe')
        if role=='payoff': energy=.99
        if role=='setup': energy*=.6
        if role=='release': energy*=.7
        slots.append(dict(at=float(a),duration=float(b-a),role=role,energy=energy,
                          strength=strength,close=role in ('release','hook','breathe')))
    return slots

def rank_shot_for_slot(feat,slot,*,used_sources=(),prev_shot=None):
    role=slot['role']
    score=(1.5 if role in ('hook','release','payoff') else .85)*feat['quality']
    score-=1.4*abs(feat['energy']-slot['energy'])
    score+=feat['face']*(.85 if slot['close'] else .1)
    if role=='payoff': score+=.7*feat['action_peak']
    if prev_shot:
        score-=.62*int(feat['src']==prev_shot['src'])
        score+=.15*int(feat['framing']!=prev_shot['framing'])
    return score-.12*list(used_sources[-5:]).count(feat['src'])
