"""Search an optional owner-cleared social catalog. Public reach is a discovery hint only."""
import json
import math
import os
from pathlib import Path
import re
import time
from .acquisition import canonical_candidate_url, normalized

def _num(v):
    try:
        n=float(v)
        return max(0.,min(n,1e12)) if math.isfinite(n) else 0.
    except (TypeError,ValueError,OverflowError):
        return 0.

def _search(platform,query,limit=12,deadline=None,**_):
    path=Path(os.environ.get('EDITOR_DATA') or Path.cwd())/'social-catalog.json'
    try:
        if path.is_symlink() or path.stat().st_size>4_000_000:
            return []
        rows=json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError,OSError):
        return []
    if not isinstance(rows,list):
        return []
    term=normalized(re.sub(r'(?i)\s*(?:edits?|footage|highlights)$','',query))
    matches=[]
    for row in rows[:5000]:
        if deadline is not None and time.monotonic()>=deadline:
            break
        if not isinstance(row,dict) or row.get('platform')!=platform or row.get('authorized') is not True:
            continue
        vid=str(row.get('id',''))
        url=canonical_candidate_url(vid,platform,row.get('url'))
        title=str(row.get('title',''))[:240]
        topic=normalized(str(row.get('subject',''))+' '+title)
        if not url or not term or term.replace(' ','') not in topic.replace(' ',''):
            continue
        matches.append(dict(id=vid,url=url,title=title,channel=str(row.get('channel',''))[:120],
                            duration=_num(row.get('duration')),views=_num(row.get('views')),
                            likes=_num(row.get('likes')),platform=platform,site=platform,
                            song=str(row.get('song') or '')[:120],purpose=row.get('purpose','raw')))
    ref=bool(re.search('edit[s]?$',query.lower()))
    return [r for r in matches if (r['purpose']=='reference')==ref][:limit]

def search_tiktok(query,**opts):
    return _search('tiktok',query,**opts)

def search_instagram(query,**opts):
    return _search('instagram',query,**opts)

def build_social_queries(name,category,brief):
    return {p:[dict(query=name,purpose='raw'),dict(query=name+' edit',purpose='reference')]
            for p in ('youtube','instagram','tiktok')}

def rank_top_performing_references(rows,limit=10):
    best={}
    for row in rows:
        if not isinstance(row,dict):
            continue
        key=(str(row.get('platform','')),str(row.get('id') or row.get('url') or ''))
        if not key[1]:
            continue
        views,likes=_num(row.get('views')),_num(row.get('likes'))
        score=math.log1p(views)+8*min(.15,likes/(views+2500))
        item={k:row[k] for k in ('title','url','channel','song','id','duration','platform') if isinstance(row.get(k),(str,int,float))}
        item.update(views=int(views),likes=int(likes),discovery_score=round(score,4))
        if key not in best or score>best[key]['discovery_score']:
            best[key]=item
    return sorted(best.values(),key=lambda x:-x['discovery_score'])[:limit]

def extract_edit_dna(rows):
    top=rank_top_performing_references(rows)
    return dict(top_performers=top,sample_count=len(top),basis='metadata only')

def discover_multiplatform(name,category,brief,*,platforms,limit_per_platform=10,yt_search_fn=None,
                           tiktok_search_fn=None,instagram_search_fn=None,deadline=None,target_vertical=False):
    funcs=dict(youtube=yt_search_fn,tiktok=tiktok_search_fn,instagram=instagram_search_fn)
    by_kind={'raw':[],'reference':[]}
    status={}
    for plat,queries in build_social_queries(name,category,brief).items():
        if plat not in platforms or funcs[plat] is None:
            continue
        status[plat]='empty'
        for q in queries:
            if deadline is not None and time.monotonic()>=deadline:
                status[plat]='deadline'
                break
            for row in (funcs[plat](q['query'],limit_per_platform) or [])[:limit_per_platform]:
                if isinstance(row,dict):
                    status[plat]='ok'
                    by_kind[q['purpose']].append(dict(row,platform=plat,**q))
    return dict(raw=by_kind['raw'],references=by_kind['reference'],platform_status=status,
                edit_dna=extract_edit_dna(by_kind['reference']))
