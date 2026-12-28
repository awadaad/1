"""Bounded learning from manually reported results on verified deliveries.

Never mix platforms, content types, duration bands or viewers in a comparison.
A creator's retention data is observational and is not evidence of causality.
"""
from collections import defaultdict
import math
import re
from statistics import median

PLATFORMS=("tiktok","youtube","instagram")


def parse(command):
    """Report views, share remaining at 3 seconds, and completion share, in percent."""
    fields=command.strip().casefold().split()
    if len(fields)!=5 or fields[1] not in PLATFORMS:
        return None
    if not re.fullmatch(r"[1-9][0-9]{0,11}",fields[2]):
        return None
    if not all(re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{1,2})?%?",s) for s in fields[3:]):
        return None
    hold,end=(float(s.rstrip("%")) for s in fields[3:])
    if not 0<=end<=hold<=100:
        return None
    return dict(platform=fields[1],views=int(fields[2]),hold=hold,complete=end)


def valid(row):
    return (isinstance(row,dict) and row.get("platform") in PLATFORMS and
            type(row.get("views")) is int and 0<row["views"]<10**12 and
            all(type(row.get(k)) in (int,float) for k in ("hold","complete")) and
            0<=row["complete"]<=row["hold"]<=100)


def collect(rows, viewer, category, length, aspect):
    """Only independent delivered edits with sufficient reach and comparable exposure vote."""
    empty=dict(approach={},treatment={},examples=0)
    if (not viewer or not category or not aspect or type(length) not in (int,float) or
            not math.isfinite(length) or length<3):
        return empty
    groups=defaultdict(dict)
    for row in rows:
        if not isinstance(row,dict) or not isinstance(row.get("outcomes"),dict):
            continue
        if row.get("viewer")!=viewer or row.get("category")!=category or row.get("aspect")!=aspect:
            continue
        duration=row.get("duration")
        if type(duration) not in (int,float) or not .8*length<=duration<=1.25*length or duration<3:
            continue
        trial=row.get("trial_job")
        if not isinstance(trial,str) or not trial:
            continue
        for platform,result in (row.get("outcomes") or {}).items():
            if not valid(result) or result["views"]<100 or result["platform"]!=platform:
                continue
            # One equal vote per edit. A viral hit cannot outweigh an entire cohort.
            groups[platform][trial]=(row,(.45*result["hold"]+.55*result["complete"])/100.)
    signals={"approach":defaultdict(list),"treatment":defaultdict(list)}
    counted=set()
    for cohort in groups.values():
        if len(cohort)<6:
            continue
        for field in signals:
            labels={r.get(field) for r,_ in cohort.values() if isinstance(r.get(field),str) and r[field]}
            for label in labels:
                same=[value for row,value in cohort.values() if row.get(field)==label]
                others=[v for r,v in cohort.values() if isinstance(r.get(field),str) and
                        r.get(field) in labels and r[field]!=label]
                if min(len(same),len(others))<3:
                    continue
                contrast=median(same)-median(others)
                if abs(contrast)<.04:
                    continue
                confidence=min(1.,math.sqrt(min(len(same),len(others))/12.))
                signals[field][label].append(max(-1.,min(1.,contrast*3.))*confidence)
                counted.update(cohort)
    result=dict(examples=len(counted))
    for k,labels in signals.items():
        limit=.04 if k=="approach" else .32
        result[k]={label:round(limit*median(vals),4) for label,vals in labels.items()}
    return result
