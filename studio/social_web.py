"""Read bounded public metadata from TikTok and Instagram or a public web index.

Only URLs built here are requested. Result links are parsed as data, never followed.
Search results carry no media permissions and never supply numerical edit profiles.
"""
import html
import json
import math
import os
import re
import threading
import time
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote, urlsplit

import requests

from .acquisition import normalized, words

ORDER = ("tiktok", "youtube", "instagram")
NAMES = dict(tiktok="TikTok", youtube="YouTube", instagram="Instagram")
ALIASES = {"yt":"youtube", "tt":"tiktok", "ig":"instagram", "reels":"instagram"}
MAX_PAGE = 3_000_000
_CACHE = {}
_BACKOFF = {}
_LOCK = threading.Lock()


def platform(row):
    value = row.get("platform") or row.get("site") or ""
    return ALIASES.get(value, value) if isinstance(value, str) else ""


def priority(row):
    if type(row.get("_platform_rank")) is int and 0 <= row["_platform_rank"] < 3:
        return row["_platform_rank"]
    key = platform(row)
    return ORDER.index(key) if key in ORDER else len(ORDER)


def identity(url, provider):
    """Return a canonical public permalink, stripping tracking and rejecting other hosts."""
    if not isinstance(url, str) or len(url)>2500 or re.search(r"[\s\\\x00-\x1f]", url):
        return None
    try:
        u = urlsplit(url)
    except ValueError:
        return None
    if u.scheme != "https" or u.netloc not in (provider+".com", "www."+provider+".com"):
        return None
    if provider=="tiktok":
        mo = re.fullmatch(r"/(@[\w.]{1,48})/video/([0-9]{15,24})/?", u.path, re.ASCII)
        if mo:
            return mo[2], "https://www.tiktok.com/"+mo[1]+"/video/"+mo[2]
    if provider=="instagram":
        mo = re.fullmatch(r"/(?:[\w.]{1,30}/)?reels?/([a-zA-Z0-9_-]{5,32})/?", u.path, re.ASCII)
        if mo:
            return mo[1], "https://www.instagram.com/reel/"+mo[1]+"/"
    return None


def number(value):
    try:
        n = float(value)
        return n if 0 < n <= 1e12 and math.isfinite(n) else 0.
    except (TypeError, ValueError, OverflowError):
        return 0.


def _text(value, limit=280):
    if not isinstance(value, str):
        return ""
    return " ".join(html.unescape(value[:2*limit]).split())[:limit]


def _obj(value):
    return value if isinstance(value,dict) else {}


def split_query(q, purpose=None):
    text = _text(q,120).strip("# ")
    if not purpose:
        purpose = "reference" if re.search(r"(?i)edits?$",text) else "raw"
    if purpose=="reference":
        text = re.sub(r"(?i)\s*edits?$","",text).strip()
    return text,purpose


def relevant(subject, caption):
    terms, seen = words(subject), words(caption)
    if not terms:
        return False
    compact = "".join(terms)
    # Allow multiword hashtags but do not match short names inside arbitrary words.
    if compact in seen or any(t in {compact+"edit", compact+"edits"} for t in seen):
        return True
    distinct = {w for w in terms if w not in ("of","the","a","and")}
    return bool(distinct and distinct.issubset(seen))


def _music(item):
    track = _obj(item.get("music"))
    track = track or _obj(_obj(_obj(item.get("clips_metadata")).get("music_info")).get("music_asset_info"))
    title = _text(track.get("title"),100)
    author = _text(track.get("authorName") or track.get("display_artist"),80)
    if not title or re.search(r"(?i)original (?:sound|audio)|son original|originalton",title):
        return ""
    return (author+" - " if author else "")+title


def _post(item, provider):
    """Extract only the small set of fields the ranker consumes."""
    url = item.get("url") or item.get("webpage_url") or item.get("embedUrl")
    caption = item.get("title") or item.get("name") or item.get("description")
    duration, plays, likes = item.get("duration"), item.get("views"), item.get("likes")
    author = item.get("channel")
    if provider=="tiktok" and isinstance(item.get("video"), dict):
        author = item.get("author")
        if isinstance(author,dict):
            author = author.get("uniqueId")
        url = f"https://www.tiktok.com/@{author}/video/{item.get('id')}"
        caption = item.get("desc") or caption
        duration = item["video"].get("duration")
        stats = _obj(item.get("stats")) or _obj(item.get("statsV2"))
        plays, likes = stats.get("playCount"), stats.get("diggCount")
    elif provider=="instagram" and (item.get("shortcode") or item.get("code")):
        if not (item.get("is_video") is True or item.get("media_type")==2 or
                item.get("product_type")=="clips" or item.get("__typename")=="GraphVideo"):
            return None
        url = "https://www.instagram.com/reel/"+str(item.get("shortcode") or item.get("code"))+"/"
        author = (_obj(item.get("owner")) or _obj(item.get("user"))).get("username")
        edges = _obj(item.get("edge_media_to_caption")).get("edges")
        caption = _obj(item.get("caption")).get("text") or caption
        if isinstance(edges,list) and edges:
            caption = _obj(_obj(edges[0]).get("node")).get("text") or caption
        duration = item.get("video_duration")
        plays = item.get("play_count") or item.get("video_view_count")
        likes = item.get("like_count") or _obj(item.get("edge_liked_by")).get("count")
    pair = identity(url,provider)
    if not pair or not _text(caption):
        return None
    ident, url = pair
    if provider=="tiktok":
        author = url.split("/@")[1].split("/")[0]
    elif not author:
        match=re.search(r"instagram\.com/([\w.]+)/reels?/", str(item.get("url","")),re.ASCII)
        if match:
            author=match[1]
    if isinstance(duration,str) and (m:=re.fullmatch(r"PT(?:(\d+)M)?(\d+(?:\.\d+)?)S",duration)):
        duration=60*number(m[1])+number(m[2])
    return dict(platform=provider,site=provider,id=ident,url=url,channel=_text(author,80),
                title=_text(caption),duration=number(duration),views=int(number(plays)),likes=int(number(likes)),
                song=_music(item))


class _Page(HTMLParser):
    """Read public links, structured page state, search snippets and RSS items."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.items=[]
        self.anchor=self.script=self.rss=self.field=None
        self.last=None
        self.snippet=False

    def handle_starttag(self,tag,attrs):
        at=dict(attrs)
        if tag=="script" and (at.get("type") in ("application/json","application/ld+json") or
                at.get("id") in ("SIGI_STATE","__UNIVERSAL_DATA_FOR_REHYDRATION__","__NEXT_DATA__")):
            self.script=[]
        elif tag=="item":
            self.rss={}
        elif self.rss is not None and tag in ("link","title","description"):
            self.field="url" if tag=="link" else tag
        elif tag=="a" and "result__snippet" in (at.get("class") or ""):
            self.snippet=True
        elif tag=="a" and at.get("href"):
            self.anchor=dict(url=at["href"],title=at.get("title") or "")
        elif tag=="img" and self.anchor:
            self.anchor["title"]+=" "+(at.get("alt") or "")

    def handle_data(self,data):
        if self.script is not None:
            self.script.append(data)
        elif self.rss is not None and self.field:
            self.rss[self.field]=(self.rss.get(self.field,"")+data)[:2600]
        elif self.anchor is not None:
            self.anchor["title"]=(self.anchor["title"]+" "+data)[:550]
        elif self.snippet and self.last:
            self.last["title"]=(self.last["title"]+" "+data)[:550]

    def handle_endtag(self,tag):
        if tag=="a":
            if self.anchor is not None:
                self.items.append(self.anchor)
                self.last=self.anchor
            self.anchor=None
            self.snippet=False
        elif tag=="item" and self.rss is not None:
            self.rss["title"]=self.rss.get("title","")+" "+self.rss.get("description","")
            self.items.append(self.rss)
            self.rss=self.field=None
        elif tag in ("link","title","description"):
            self.field=None
        elif tag=="script" and self.script is not None:
            try:
                self.items.append(json.loads("".join(self.script)))
            except (ValueError,RecursionError):
                pass
            self.script=None


def parse(body, provider, subject, purpose, source, limit):
    if len(body)>MAX_PAGE or limit<=0:
        return []
    if source=="brave" or body.lstrip().startswith(("{","[")):
        data=json.loads(body)
        if source=="brave":
            data=_obj(_obj(data).get("web")).get("results") or []
        items=[data]
    else:
        page=_Page()
        page.feed(body)
        page.close()
        items=page.items
    best={}
    stack=items[::-1]
    for _ in range(30000):
        if not stack:
            break
        item=stack.pop()
        if isinstance(item,list):
            stack.extend(reversed(item[:1200]))
            continue
        if not isinstance(item,dict):
            continue
        if any(k in item for k in ("video","url","embedUrl","webpage_url","code","shortcode")):
            url=item.get("url")
            if isinstance(url,str) and len(url)<2600:
                if source=="duckduckgo" and url.startswith(("//duckduckgo.com/l/?","https://duckduckgo.com/l/?","/l/?")):
                    url=(parse_qs(urlsplit(url).query).get("uddg") or [""])[0]
                if source=="public" and url.startswith("/") and not url.startswith("//"):
                    url="https://www."+provider+".com"+url
                item=dict(item,url=url)
            if source=="brave":
                item=dict(item,title=re.sub(r"<[^>]{1,60}>"," ",str(item.get("title") or "")+" "+str(item.get("description") or "")))
            row=_post(item,provider)
            if row:
                text=row["title"]+" "+row["channel"]
                is_edit=bool(re.search(r"(?i)edits?\b|#(?:velocity|amv|fanvid|aftereffects|capcut)\b",row["title"]))
                if relevant(subject,text) and (is_edit or purpose=="raw") and (not is_edit or purpose=="reference"):
                    row.update(discovery=source,purpose=purpose)
                    old=best.get(row["id"])
                    if not old or (bool(row["duration"]),row["views"],len(row["title"])) > (
                            bool(old["duration"]),old["views"],len(old["title"])):
                        best[row["id"]]=row
        stack.extend(v for v in reversed(item.values()) if isinstance(v,(dict,list)))
    return sorted(best.values(),key=lambda r:(-r["views"],-r["likes"]))[:limit]


def _endpoints(provider, subject, purpose):
    tag=quote(normalized(subject)[:80]+("edit" if purpose=="reference" else ""))
    if provider=="tiktok":
        yield "public", "https://www.tiktok.com/tag/"+tag
    else:
        yield "public", "https://www.instagram.com/explore/tags/"+tag+"/"
    site="tiktok.com inurl:video" if provider=="tiktok" else "instagram.com/reel/"
    query = quote("site:"+site+" "+subject+(" edit" if purpose=="reference" else " footage"),safe="")
    if os.getenv("EDITOR_BRAVE_SEARCH_KEY","").strip():
        yield "brave", "https://api.search.brave.com/res/v1/web/search?count=15&q="+query
    yield "duckduckgo", "https://html.duckduckgo.com/html/?q="+query
    yield "bing", "https://www.bing.com/search?format=rss&q="+query


def _read(url,left):
    headers={"User-Agent":"EditorAI/10.0.4 (public reference research)",
             "Accept":"text/html, application/rss+xml, application/json"}
    if url.startswith("https://api.search.brave.com/res/v1/web/search?"):
        headers["X-Subscription-Token"]=os.environ["EDITOR_BRAVE_SEARCH_KEY"].strip()
        headers["Accept"]="application/json"
    end=time.monotonic()+left
    # Prepare without session auth or netrc. Honor platform proxy and CA settings.
    with requests.Session() as session:
        req=requests.Request("GET",url,headers=headers).prepare()
        cfg=session.merge_environment_settings(req.url,{},True,None,None)
        with session.send(req,allow_redirects=False,timeout=(min(2.,left),min(3.,left)),**cfg) as response:
            if response.status_code in (401,403,429) or 300<=response.status_code<400:
                return "", "restricted"
            if response.status_code!=200:
                return "", "unavailable"
            kind=response.headers.get("Content-Type","").lower().split(";")[0]
            if kind not in {"text/html","application/xhtml+xml","application/json","application/rss+xml",
                            "application/xml","text/xml","text/plain"}:
                return "", "unsupported"
            buf=bytearray()
            for chunk in response.iter_content(chunk_size=32768):
                if time.monotonic()>=end:
                    return "", "timeout"
                if len(buf)+len(chunk)>MAX_PAGE:
                    return "", "oversize"
                buf.extend(chunk)
            text=buf.decode("utf-8","replace")
            if re.search(r"(?i)<title[^>]*>[^<]{0,80}(?:captcha|login|sign in|log in|verification|challenge)|"
                         r'id="(?:captcha-verify-container|challenge-form)"',text[:100000]):
                return "", "restricted"
            return text, "ok"


class Results(list):
    def __init__(self, rows=(), *, status="empty", source="", cached=False, attempts=None):
        super().__init__(rows)
        self.status=status
        self.source=source
        self.cached=cached
        self.attempts=attempts or {}


def discover(provider, subject, purpose, limit=15, deadline=None, cancel=None, fetch=None):
    """Retry independent public indexes, never a blocked origin or login wall."""
    if provider not in ("tiktok","instagram") or not normalized(subject) or limit<=0:
        return Results()
    end=min(deadline if deadline is not None else math.inf,time.monotonic()+9.)
    key=(provider,subject.casefold(),purpose, bool(os.getenv("EDITOR_BRAVE_SEARCH_KEY")))
    with _LOCK:
        hit=_CACHE.get(key) if fetch is None else None
        if hit and hit[0]>time.monotonic():
            result=hit[1]
            return Results([dict(x) for x in result[:limit]],status=result.status,source=result.source,
                           attempts=result.attempts.copy(),cached=True)
    attempts={}
    result=None
    for source,url in _endpoints(provider,subject,purpose):
        if cancel:
            cancel()
        left=end-time.monotonic()
        if left<=.1:
            attempts[source]="timeout"
            break
        host=urlsplit(url).netloc
        with _LOCK:
            cooldown,reason=_BACKOFF.get(host,(0,"")) if fetch is None else (0,"")
        if cooldown>time.monotonic():
            attempts[source]=reason
            continue
        try:
            body, status=(fetch or _read)(url,min(left,3.8))
            rows=parse(body,provider,subject,purpose,source,25) if status=="ok" else []
        except (requests.Timeout,TimeoutError):
            rows,status=[],"timeout"
        except requests.exceptions.ProxyError:
            rows,status=[],"proxy blocked"
        except (requests.RequestException, OSError):
            rows,status=[],"unavailable"
        except (ValueError,TypeError,KeyError,OverflowError,RecursionError,AssertionError):
            rows,status=[],"invalid response"
        if cancel:
            cancel()
        attempts[source]=status if status!="ok" or rows else "empty"
        if status in ("restricted","proxy blocked") and fetch is None:
            with _LOCK:
                _BACKOFF[host]=(time.monotonic()+(600 if status=="restricted" else 60),status)
        if rows:
            result=Results(rows,status="ok",source=source,attempts=attempts)
            break
    if result is None:
        reason=next((x for x in ("restricted","proxy blocked","timeout","unavailable","invalid response","oversize","unsupported")
                     if x in attempts.values()),"empty")
        result=Results(status=reason,attempts=attempts)
    if fetch is None:
        with _LOCK:
            if len(_CACHE)>=100:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[key]=(time.monotonic()+(900 if result else 60),result)
    return Results([dict(r) for r in result[:limit]],status=result.status,source=result.source,
                   attempts=attempts.copy())
