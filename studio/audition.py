"""Compare rough cuts assembled from real 4 Hz video observations, before expensive rendering.

This is a low resolution edit decision aid. It does not infer a subject's identity,
the truth of a claim, the quality of final effects, or human preference. No images
or untrusted text enter the saved decision record.
"""
from collections import Counter
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import campaign


def capture(frame):
    """Fixed small color proxy, used for comparisons only."""
    return cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA)


def _observe(source, center, span):
    bank = source.get("_proxy")
    interval = source.get("_proxy_interval", .25)
    if not isinstance(bank, np.ndarray) or bank.ndim != 4 or bank.shape[1:] != (27,48,3):
        return None
    if (not len(bank) or bank.dtype!=np.uint8 or not math.isfinite(center) or
            not math.isfinite(interval) or interval <= 0 or center < 0):
        return None
    # Short shots may have just one independent observation. Do not extrapolate motion.
    if center > (len(bank)-.5)*interval:
        return None
    indices = np.rint((center + np.array([-.36,0.,.36])*span)/interval).astype(int)
    return bank[np.clip(indices, 0, len(bank)-1)]


def stable_detail(source, start, span, crop_ratio):
    """Choose a fixed crop only when the same detail holds across the shot.

    A specular highlight can move much faster than the product. Reward edge
    structure that lasts and sits near the middle of a proposed crop. Reject
    uniform views, competing peaks, and subjects that travel out of frame.
    """
    if not .12<=crop_ratio<.65 or span<.55:
        return None
    frames=_observe(source,start+span*.5,span)
    if frames is None or span<2*source.get("_proxy_interval",.25):
        return None
    gray=frames.astype(np.float32).mean(-1)
    edges=np.abs(np.diff(gray,axis=1,prepend=gray[:,:1]))+np.abs(np.diff(gray,axis=2,prepend=gray[:,:,:1]))
    saliency=np.minimum(edges,65.)[:,3:-3,:].mean(1)
    x=(np.arange(gray.shape[2])+.5)/gray.shape[2]
    choices=x[(x>=crop_ratio/2)&(x<=1.-crop_ratio/2)]
    mask=np.maximum(0.,1.-((x[None,:]-choices[:,None])/(crop_ratio*.5))**2)
    scores=saliency@mask.T/mask.sum(1)
    if np.min(scores.max(1))<5.:
        return None
    norm=scores/scores.max(1,keepdims=True)
    evidence=.6*norm.min(0)+.4*norm.mean(0)
    pick=np.argmax(evidence-.1*abs(choices-.5))
    rivals=evidence[np.abs(choices-choices[pick])>=.83*crop_ratio]
    if norm[:,pick].min()<.77 or (len(rivals) and rivals.max()>evidence[pick]-.11):
        return None
    return float(choices[pick])


def _normalize(values):
    lo, hi = np.percentile(values, [10,90])
    if hi <= lo + 1.e-5:
        return np.full_like(values, .5, dtype=float)
    return np.clip((values-lo)/(hi-lo), 0., 1.)


def _qualities(strips):
    gray = strips[:,1].mean(axis=-1)
    texture = np.abs(np.diff(gray,axis=1)).mean((1,2)) + np.abs(np.diff(gray,axis=2)).mean((1,2))
    texture = np.minimum(1.,texture*10.)
    clipped = ((gray<.025)|(gray>.975)).mean((1,2))
    useful = (1.-clipped)*(.5+.5*texture)
    movement = np.abs(np.diff(strips,axis=1)).mean((1,2,3,4))
    return useful,movement


def _distances(strips):
    # Compare pattern as well as color. A recolor of the same view isn't a fresh angle.
    gray = strips[:,1].mean(-1)
    centered = gray-gray.mean((1,2),keepdims=True)
    pattern = centered/(centered.std((1,2),keepdims=True)+.035)
    detail = np.abs(np.diff(pattern,axis=0)).mean((1,2))
    cuts = np.abs(strips[:-1,2]-strips[1:,0]).mean((1,2,3))
    return np.minimum(1.,.60*detail+.40*np.minimum(cuts*4.,1.)),cuts


def _score(strips, sources, target, payoff, durations, cost, base_cost, approach, prior):
    """Independent checks performed on the assembled preview, not its proposal weights."""
    usable, motion = _qualities(strips)
    change, intensity = _distances(strips)
    # Anchor attention in an intelligible first shot. Strong motion alone is insufficient.
    opening = .72*usable[0]+.28*min(1.,change[0]*1.6)
    ending = .75*usable[-1]+.25*min(1.,durations[-1]/.75)
    rhythm = .5
    if motion.std()>.004 and np.std(target)>.05:
        rhythm = float(1.-np.average(abs(_normalize(motion)-target),weights=np.minimum(1.,durations)))
    contrast = .5
    if 0 < payoff < len(sources):
        attack = min(1.,max(0.,(motion[payoff]-motion[payoff-1])*6.+.45))
        contrast = .5*attack+.5*min(1.,change[payoff-1]*1.45)
    repeats = int((change < .105).sum())
    jolts = int(((intensity>.56) & (durations[1:]<.32)).sum())
    diversity = len(set(sources))/len(sources)
    adj = sum(a==b for a,b in zip(sources,sources[1:]))
    loss = max(0.,cost-base_cost)
    credit = min(.045,max(-.045,float(prior.get(approach,0.))))
    score = (.20*opening+.11*ending+.20*usable.mean()+.16*rhythm+.13*contrast+
             .08*diversity+.12*np.mean(np.minimum(1.,change*2.))-
             (.24*repeats+.18*jolts+.07*adj)/(len(sources)-1)-.15*loss+credit)
    return dict(approach=approach,score=round(float(score),5),hook=round(float(opening),3),
                ending=round(float(ending),3),motion_fit=round(rhythm,3),payoff=round(float(contrast),3),
                similar_joins=repeats,abrupt_joins=jolts,prior=round(credit,4),sources=len(set(sources)))


def energy_curve(durations, choreography, music):
    """Use actual energy in the selected window only. Keep editorial intent for quiet openings."""
    target=np.array([float(slot.get("target_energy",slot.get("energy",.5))) for slot in choreography])
    if len(target)!=len(durations) or not np.isfinite(target).all():
        target=np.full(len(durations),.5)
    times=np.cumsum(durations)-durations*.5
    if isinstance(music,dict):
        acc=music.get("acc")
        env=acc.get("energy") if isinstance(acc,dict) else None
        if env is not None and len(env):
            idx=np.rint(100.*(times+float(music.get("start",0.)))).astype(int)
            if np.all((idx>=0)&(idx<len(env))):
                observed=np.asarray(env)[idx]
                if np.isfinite(observed).all() and np.ptp(observed)>.025:
                    target=.65*target+.35*_normalize(observed)
    return np.clip(target,0.,1.)


def audition(sources, durations, cost, initial, moments, *, choreography=(), music=None,
             payoff=None, forced=None, limits=None, prior=None, campaign_roles=None,
             variant=0, cancel=None, observe=None, previous_openings=()):
    """Try constrained alternative assignments. Keep the approved baseline on sparse evidence.

    Each entry in moments is (source, center). Campaign jobs instead have one
    feasible window per slot and angle. Fixed story beats cannot move.
    """
    durations=np.asarray(durations,float)
    n=len(durations)
    original=tuple(int(j) for j in initial)
    baseline=(original,{"status":"insufficient visual evidence"})
    if (not 3<=n<=160 or len(original)!=n or len(set(original))!=n or
            not np.isfinite(durations).all() or np.any(durations<=0)):
        return baseline
    cost=np.asarray(cost,dtype=float)
    if cost.ndim!=2 or len(cost)!=n or not 1<=cost.shape[1]<=2400 or np.isnan(cost).any():
        return baseline
    fixed=forced or {}
    if (any(not 0<=i<n or original[i]!=j for i,j in fixed.items()) or
            any(not 0<=j<cost.shape[1] for j in original)):
        return baseline
    brand=bool(campaign_roles)
    if len(campaign_roles if brand else moments)!=cost.shape[1]:
        return baseline
    if brand and campaign_roles[original[-1]] not in ("hero","reveal","wide"):
        return baseline
    bank={}
    def sample(i, j):
        if brand:
            if (i,j) not in moments:
                return None
            window=moments[i,j]
            si,center=window["src"],window["s"]+window["span"]*.5
        else:
            si,center=moments[j]
        if not 0<=si<len(sources):
            return None
        key=(si,center,round(float(durations[i]),2))
        if key not in bank:
            bank[key]=_observe(sources[si],center,float(durations[i]))
        return si,bank[key]
    indices=np.arange(n)
    base_cost=float(cost[indices,original].mean())
    if not math.isfinite(base_cost):
        return baseline
    target=energy_curve(durations,choreography,music)
    payoff=int(payoff) if payoff is not None and 0< payoff<n else int(np.argmax(target[1:]))+1
    if (music or {}).get("drop") is not None:
        slot=int(np.argmin(abs(np.cumsum(durations)-durations-float(music["drop"]))))
        if 0<slot<n:
            payoff=slot
    proposal_cost=cost.copy()
    # Do not let an extremely weak shot win solely because of motion.
    if not brand:
        proposal_cost[proposal_cost>cost[indices,original,None]+1.65]=np.inf
    for i,j in fixed.items():
        proposal_cost[i,:]=np.inf
        proposal_cost[:,j]=np.inf
        proposal_cost[i,j]=cost[i,j]
    proposals=[("director",original)]
    options=[]
    if brand:
        for alt,label in enumerate(("hero first","detail reveal","show in use","signature first")):
            trial=proposal_cost.copy()
            for i in range(n):
                for j,role in enumerate(campaign_roles):
                    if i==n-1 and role not in ("hero","reveal","wide"):
                        trial[i,j]=np.inf
                    else:
                        trial[i,j]+=campaign.shot_priority(i,n,role,variant)-campaign.shot_priority(i,n,role,alt)
            options.append((label,trial))
    else:
        # Pool-wide observations are cheap. Only selected cuts need timed proxy playback.
        seen=[]
        for j,(si,center) in enumerate(moments):
            if cancel and j%64==0:
                cancel()
            if not 0<=si<len(sources):
                return baseline
            strip=_observe(sources[si],center,.75)
            if strip is not None:
                seen.append((j,strip))
        if len(seen)<max(n,3):
            return baseline
        # Avoid a large float copy on long source pools.
        columns=np.asarray([j for j,_ in seen])
        values=[_qualities(np.array([s for _,s in seen[b:b+64]],np.float32)/255.) for b in range(0,len(seen),64)]
        quality=np.concatenate([q for q,_ in values])
        movement=_normalize(np.concatenate([m for _,m in values]))
        base=proposal_cost.copy()
        base[:,columns]+=.30*(1.-quality)[None,:]
        for label in ("action first","build suspense","echo opening","visual contrast"):
            trial=base.copy()
            curve=target.copy()
            if label=="action first":
                curve[0]=1.
                trial[0,columns]-=1.1*(movement*quality)
            elif label=="build suspense":
                curve[:payoff]=np.linspace(.2,.72,payoff,endpoint=False)
                curve[payoff]=1.
                trial[payoff,columns]-=movement*quality
            elif label=="echo opening":
                first=sample(0,original[0])
                if first is None or first[1] is None:
                    continue
                colors=np.array([s[1].mean((0,1)) for _,s in seen])/255.
                distances=np.abs(colors-first[1][1].mean((0,1))/255.).mean(-1)
                trial[-1,columns]+=1.7*distances-.7*quality
                trial[0,original[0]]-=1.
            else:
                curve[::2]*=.48
                curve[1::2]=np.minimum(1.,curve[1::2]+.35)
            trial[:,columns]+=.90*np.abs(curve[:,None]-movement[None,:])
            options.append((label,trial))
    for label,trial in options:
        if cancel:
            cancel()
        try:
            rows,cols=linear_sum_assignment(trial)
        except ValueError:
            continue
        key=tuple(int(j) for j in cols)
        if len(rows)==n and key not in {seq for _,seq in proposals}:
            proposals.append((label,key))
    ranked=[]
    max_allowed={}
    for label,seq in proposals:
        samples=[sample(i,j) for i,j in enumerate(seq)]
        if any(s is None or s[1] is None for s in samples):
            if seq==original:
                return baseline
            continue
        ids=[si for si,_ in samples]
        counts=Counter(ids)
        if seq==original:
            max_allowed={si:max(counts[si],(limits or {}).get(si,n)) for si in range(len(sources))}
        if any(count>max_allowed[si] for si,count in counts.items()):
            continue
        strips=np.array([s for _,s in samples],np.float32)/255.
        if observe:
            observe(label,strips,durations)
        # Campaign costs include a proposal's preferred role order. Let the independent
        # review compare all approved reveal orders without penalizing alternatives twice.
        sequence_cost=base_cost if brand else float(cost[indices,seq].mean())
        assessment=_score(strips,ids,target,payoff,durations,sequence_cost,base_cost,label,prior or {})
        assessment["opening_source"]=int(ids[0])
        if brand:
            assessment["opening_role"]=campaign_roles[seq[0]]
        if ranked and (assessment["similar_joins"]>ranked[0][1]["similar_joins"]
                       or assessment["abrupt_joins"]>ranked[0][1]["abrupt_joins"]):
            assessment["rejected"]="additional repeated or abrupt cuts"
        ranked.append((seq,assessment))
    if not ranked:
        return baseline
    winner,record=max((entry for entry in ranked if "rejected" not in entry[1]),key=lambda row:row[1]["score"])
    if record["score"] < ranked[0][1]["score"]+.008:
        winner,record=ranked[0]
    # Explore a genuinely different opening if it remains competitive. A
    # weak or repetitive challenger never earns a render for novelty alone.
    distinct=False
    if previous_openings and record["opening_source"] in previous_openings and 0 not in fixed:
        fresh=[(seq,row) for seq,row in ranked if "rejected" not in row and
               row["opening_source"] not in previous_openings and
               row["score"]>=record["score"]-.06 and row["hook"]>=max(.55,record["hook"]-.12) and
               row["ending"]>=record["ending"]-.16]
        if fresh:
            winner,record=max(fresh,key=lambda x:x[1]["score"])
            distinct=True
    return winner,dict(alternate_opening=distinct,status="compared" if len(ranked)>1 else "single feasible cut",
                       chosen=record["approach"],payoff_slot=payoff,shots=n,previews=[r for _,r in ranked])
