"""Public response contracts and integration. No cookies, network traffic or real social posts."""
from contextlib import ExitStack
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch, Mock

import requests

import editor_ai as editor
from studio import references, social_sources, social_web as web, telegram_ux

TID="7123456789012345678"
IGID="ExAmPle_431"
TT="https://www.tiktok.com/@north/video/"+TID
IG="https://www.instagram.com/reel/"+IGID+"/"
YID="W9_SWmGBbTE"
YT="https://www.youtube.com/shorts/"+YID


def tiktok_html():
    data={"__DEFAULT_SCOPE__":{"webapp.video-detail":{"itemInfo":{"itemStruct":{
        "id":TID, "desc":"Ava Star #football #velocityedit", "author":{"uniqueId":"north"},
        "video":{"duration":17,"playAddr":"untrusted"},
        "stats":{"playCount":5500,"diggCount":365},
        "music":{"title":"First Cut","authorName":"Demo DJ"}
    }}}}}
    return '<script id="__UNIVERSAL_DATA_FOR_REHYDRATION__" type="application/json">'+json.dumps(data)+'</script>'


def instagram_html():
    data={"data":{"hashtag":{"edge_hashtag_to_media":{"edges":[{"node":{
        "__typename":"GraphVideo","shortcode":IGID,"is_video":True,"video_duration":12.42,
        "edge_media_to_caption":{"edges":[{"node":{"text":"Ava Star football velocity edit"}}]},
        "edge_liked_by":{"count":450},"video_view_count":998,"owner":{"username":"south"}
    }}]}}}}
    return '<script type="application/json">'+json.dumps(data)+'</script>'


def youtube():
    return dict(id=YID,url=YT,site="yt",channel="east",title="Ava Star football edit",
                duration=21,views=20000000,license="standard")


def mock_process(cmd,**kwargs):
    if any("ytsearch" in str(x) for x in cmd):
        return Mock(stdout=json.dumps(dict(entries=[youtube()])).encode(),stderr=b"")
    return Mock(stdout=b'{"license":"standard"}',stderr=b"")


class PageTests(unittest.TestCase):
    def setUp(self):
        self.home=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ,EDITOR_DATA=str(self.home),EDITOR_SOCIAL_SEARCH="auto",
                                     EDITOR_BRAVE_SEARCH_KEY=""))
        self.enterContext(patch.dict(web._CACHE,{},clear=True))
        self.enterContext(patch.dict(web._BACKOFF,{},clear=True))
        self.enterContext(patch.dict(editor.YT_BLOCK,bot=False,tiktok=False,instagram=False))
        self.enterContext(patch.object(editor,'DL_ERRORS',[]))
        self.enterContext(patch.object(editor,"CACHE",self.home))
        editor.CANCEL.clear()
        self.addCleanup(editor.CANCEL.clear)

    def test_native_pages_preserve_identity_song_and_ignore_playback_urls(self):
        t=web.parse(tiktok_html(),"tiktok","Ava Star","reference","public",12)
        i=web.parse(instagram_html(),"instagram","Ava Star","reference","public",12)
        self.assertEqual((len(t),len(i)),(1,1))
        self.assertEqual((t[0]["url"],t[0]["views"],t[0]["song"]),(TT,5500,"Demo DJ - First Cut"))
        self.assertEqual((i[0]["url"],i[0]["channel"],i[0]["duration"]),(IG,"south",12.42))
        for post in (t[0],i[0]):
            self.assertNotIn("playAddr",post)
            self.assertFalse(references.visual_allowed(post))
        self.assertEqual(web.parse(tiktok_html(),"tiktok","Ava Star","raw","public",10),[])

    def test_indexed_results_resolve_only_canonical_post_links(self):
        from urllib.parse import quote
        ddg='<a class="result__a" href="//duckduckgo.com/l/?uddg='+quote(TT+'?utm=abc',safe='')+'">Ava Star</a>'
        ddg+='<a class="result__snippet" href="/">#velocityedit 2026</a>'
        ddg+='<a href="https://www.tiktok.com.evil.example/@north/video/'+TID+'">Ava Star edit</a>'
        self.assertEqual([r["url"] for r in web.parse(ddg,"tiktok","Ava Star","reference","duckduckgo",3)],[TT])
        rss='<rss><channel><item><title>Ava Star</title><link>'+IG+'</link><description>edit #noir</description></item></channel></rss>'
        self.assertEqual(web.parse(rss,"instagram","Ava Star","reference","bing",10)[0]["url"],IG)
        br=json.dumps(dict(web=dict(results=[dict(title="Ava",url=TT,description="<b>Star</b> edit")])))
        self.assertEqual(web.parse(br,"tiktok","Ava Star","reference","brave",1)[0]["url"],TT)

    def test_multilingual_tags_and_sparse_links(self):
        body='<a href="/@north/video/'+TID+'"><img alt="#كرةقدمedit"></a>'
        self.assertEqual(len(web.parse(body,"tiktok","كرة قدم","reference","public",1)),1)
        self.assertFalse(web.parse(body,"tiktok","Max","reference","public",1))
        self.assertFalse(web.relevant("Ava","java script edit"))
        self.assertFalse(web.relevant("Kai","Makai edit"))
        self.assertTrue(web.relevant("BMW M4","#bmwm4edit"))
        self.assertFalse(web.parse(instagram_html(),"instagram","Ava Star","reference","public",0))

    def test_malformed_and_wrong_posts_are_rejected(self):
        for url in ("http://www.tiktok.com/@a/video/"+TID,TT+"0/other",TT.replace("www.","user@"),
                    TT.replace("com/","com:443/"),TT.replace("@north","../other"),"https://[broken"):
            self.assertIsNone(web.identity(url,"tiktok"))
        for url in (IG.replace("/reel/","/p/"),IG.replace("www.","user@"),IG+"more/",IG.replace("com/","com.bad/")):
            self.assertIsNone(web.identity(url,"instagram"))
        self.assertFalse(references.canonical(dict(id="Another",url=IG,site="instagram")))
        self.assertEqual(references.canonical(dict(id=IGID,url=IG+"?igsh=test",site="instagram")),("instagram:"+IGID,IG))
        self.assertEqual(web.number("nan"),0)
        self.assertFalse(web.parse(tiktok_html(),"tiktok","another athlete","reference","public",1))

    def test_index_failover_isolated_from_native_challenge(self):
        pages=iter([("","restricted"),('<a href="'+TT+'">Ava Star edit</a>',"ok")])
        with patch.object(web,"_read",side_effect=lambda *args:next(pages)) as read:
            fresh=editor._search("Ava Star edit",10,"tiktok")
            again=editor._search("Ava Star edit",10,"tiktok")
        self.assertEqual(read.call_count,2)
        self.assertEqual(fresh[0]["url"],TT)
        self.assertEqual(fresh.attempts,{"public":"restricted","duckduckgo":"ok"})
        self.assertFalse(fresh.cached)
        self.assertTrue(again.cached)
        self.assertIn("cached",social_sources.status_line({"tiktok":social_sources.describe(again)}))

    def test_request_deadlines_invalid_data_and_cancel(self):
        fetch=Mock(side_effect=requests.Timeout())
        self.assertEqual(web.discover("tiktok","Ava Star","reference",deadline=0,fetch=fetch).status,"timeout")
        fetch.assert_not_called()
        self.assertEqual(web.discover("instagram","Ava Star","reference",fetch=fetch).status,"timeout")
        self.assertEqual(web.discover("instagram","Ava Star","reference",fetch=lambda *a:("{broken","ok")).status,
                         "invalid response")
        with self.assertRaises(editor.Cancelled):
            web.discover("instagram","Ava Star","reference",cancel=Mock(side_effect=editor.Cancelled),fetch=fetch)
        with patch.object(web,"_read",side_effect=editor.Cancelled):
            with self.assertRaises(editor.Cancelled):editor.reference_search("Ava Star edit",platforms="tiktok")

    def test_reader_rejects_redirects_login_binary_oversize_and_cross_service_secret(self):
        sent=[]
        def send(req,**opts):
            sent.append((req,opts))
            r=requests.Response()
            r.status_code=200
            r.headers["Content-Type"]="text/html"
            r.raw=BytesIO(b"<title>Log in</title>")
            return r
        with patch.dict(os.environ,EDITOR_BRAVE_SEARCH_KEY="fake-index-key"),patch.object(requests.Session,"send",side_effect=send):
            for name,url in web._endpoints("tiktok","Ava Star","reference"):
                self.assertEqual(web._read(url,1)[1],"restricted")
                req,kw=sent[-1]
                self.assertEqual("X-Subscription-Token" in req.headers,name=="brave")
                self.assertNotIn("Cookie",req.headers)
                self.assertNotIn("fake-index-key",req.url)
                self.assertFalse(kw["allow_redirects"])
        for code,kind,data,expected in [(302,"text/html",b"","restricted"),(429,"text/html",b"","restricted"),
                (200,"video/mp4",b"","unsupported"),(200,"application/json",b"x"*(web.MAX_PAGE+1),"oversize")]:
            r=requests.Response()
            r.status_code=code
            r.headers["Content-Type"]=kind
            r.raw=BytesIO(data)
            with patch.object(requests.Session,"send",return_value=r):
                self.assertEqual(web._read("https://www.tiktok.com/tag/ava",2)[1],expected)

    def test_catalog_mode_never_uses_web(self):
        row=dict(id=IGID,url=IG,platform="instagram",purpose="reference",authorized=True,
                 subject="Ava Star",title="Ava Star edit",duration=17.)
        (self.home/"social-catalog.json").write_text(json.dumps([row,dict(row,url="https://example.net/")]))
        with patch.dict(os.environ,EDITOR_SOCIAL_SEARCH="catalog"),patch.object(web,"_read",side_effect=AssertionError):
            data=editor._search("Ava Star edit",10,"instagram")
            self.assertEqual(len(data),1)
            self.assertEqual(data.source,"catalog")
            self.assertEqual(editor._search("Ava Star edit",10,"tiktok").status,"catalog only")


    def test_reference_order_and_measured_gate_with_real_index(self):
        calls=[]
        def pages(url,left):
            if "instagram.com" in url:
                calls.append("instagram")
                return instagram_html(),"ok"
            calls.append("tiktok")
            return tiktok_html(),"ok"
        def metadata(cmd,**kwargs):
            if any("ytsearch" in str(x) for x in cmd):calls.append("youtube")
            return mock_process(cmd,**kwargs)
        from concurrent.futures import ThreadPoolExecutor
        submitted=[]
        class SubmissionOrder(ThreadPoolExecutor):
            def submit(self,fn,*args,**kwargs):
                if args and args[0] in web.ORDER:
                    submitted.append(args[0])
                return super().submit(fn,*args,**kwargs)
        with (patch("concurrent.futures.ThreadPoolExecutor",SubmissionOrder),
              patch.object(web,"_read",side_effect=pages),patch.object(editor,"_ytdlp",return_value=["downloader"]),
              patch.object(editor,"sh",side_effect=metadata),patch.object(editor,"_stream_reference_visual",side_effect=AssertionError)):
            info=editor.find_inspiration("Ava Star edit",self.home,None,topic="Ava Star",category="football")
        # Request priority is deterministic. Scheduling of workers is not.
        self.assertEqual(submitted[:3],list(web.ORDER))
        self.assertEqual(set(calls),set(web.ORDER))
        self.assertEqual(info["platform_status"],dict.fromkeys(web.ORDER,"ok"))
        self.assertEqual(info["found"],3)
        self.assertEqual(info["knowledge"],3)
        self.assertFalse(info.get("learned"))
        self.assertNotIn("shot",info)
        self.assertEqual(info["song_evidence"][0]["platform"],"tiktok")
        self.assertEqual(info["style_learning"]["labels"]["hint_counts"],{"velocity_flow":2})
        self.assertEqual([r["platform"] for r in info["top_performers"]],list(web.ORDER))
        with references.Index(self.home/"reference_index.sqlite3") as index:
            self.assertEqual(len(index.retrieve("Ava Star")),3)
        self.assertEqual(telegram_ux.CHOICES["platforms"],("all",*web.ORDER))

    def test_youtube_rejection_does_not_skip_instagram_or_stall(self):
        def read(q,n,site,*,deadline=None):
            if site=="yt":return editor.SearchUnavailable("YouTube restricted this search.")
            if site=="tiktok":raise OSError("connection lost")
            return web.parse(instagram_html(),"instagram","Ava Star","reference","public",1)
        with patch.object(editor,"_search",side_effect=read) as search:
            found,status=editor.reference_search("Ava Star edit",extra_queries=["unused","later"])
        self.assertEqual([a.args[2] for a in search.call_args_list],["tiktok","yt","instagram"])
        self.assertEqual([entry["url"] for entry in found],[IG])
        self.assertEqual([status[p]["status"] for p in web.ORDER],["unavailable","restricted","ok"])

    def test_subject_search_preserves_explicit_choices_across_music_and_study(self):
        with patch.object(editor,"_search",return_value=[]) as search:
            data=editor.find_inspiration("Ava Star edit",self.home,None,topic="Ava Star",platforms="ig")
            editor.research_tracks("Ava Star","football",self.home,insp=data,platforms="ig")
            editor.replay_research(dict(inspire=True,song="Example",platforms="ig"),{"source":"authorized local library"},75)
            editor.learn_sources("Ava Star edit 5",platforms="ig")
        self.assertEqual([a.args[2] for a in search.call_args_list],["instagram","instagram"])
        self.assertEqual(data["platform_status"],dict(instagram="empty"))
        self.assertEqual(editor._resolve_platforms("ig+tt+yt"),web.ORDER)
        self.assertEqual(editor._resolve_platforms("ig+tt"),("tiktok","instagram"))
        self.assertEqual(editor._resolve_platforms(None),web.ORDER)

    def test_study_round_robin_and_direct_instagram(self):
        rows={"tiktok":web.parse(tiktok_html(),"tiktok","Ava Star","reference","public",1),
              "instagram":web.parse(instagram_html(),"instagram","Ava Star","reference","public",1),
              "yt":[youtube()]}
        with patch.object(editor,"_search",side_effect=lambda q,n,site,**kw:rows[site]):
            self.assertEqual(editor.learn_sources("Ava Star 3"),[("url",TT),("url",YT),("url",IG)])
        meta=Mock(stdout=json.dumps(dict(id=IGID,title="Original cut",license="standard")).encode())
        with (patch.object(editor,"_ytdlp",return_value=[]),patch.object(editor,"sh",return_value=meta) as read,
              patch.object(editor,"_stream_reference_visual",side_effect=AssertionError)):
            self.assertEqual(editor.study_link(IG+"?tracking=x"),(None,"Original cut"))
            self.assertIn("--skip-download",read.call_args.args[0])
            self.assertEqual(read.call_args.args[0][-1],IG)

    def test_failing_transport_stops_only_its_own_provider(self):
        self.assertTrue(editor._remote_attempt_error(b"HTTP 429",url=TT))
        self.assertTrue(editor._blocked(dict(url=TT)))
        self.assertFalse(editor._blocked(youtube()))
        self.assertFalse(editor._blocked(dict(url=IG)))
        editor._dl_error(b"sign in to confirm",YT)
        self.assertTrue(editor._blocked(youtube()))
        self.assertFalse(editor._blocked(dict(url=IG)))
        with patch.object(editor,"_search",return_value=[]) as handle:
            _,status=editor.reference_search("Ava Star edit")
            self.assertEqual(handle.call_count,1)
            self.assertEqual(status["instagram"]["status"],"empty")

    def test_discovery_footage_order_and_approved_fallback(self):
        order=[]
        available=[]
        def read(q,n,site,**kwargs):
            order.append(site)
            if site=="tiktok":return web.Results(status="restricted")
            if site=="yt":return editor.SearchUnavailable("YouTube restricted this search.")
            return [dict(id=IGID,url=IG,duration=15,channel="south",platform="instagram",title="Ava Star practice",
                         discovery="catalog",purpose="raw")]
        def screen(rows,*a,**kw):
            return [dict(r,cls="highly relevant",why=[],qwhy=[],R=.9,Q=1.,meta=dict(max_h=720)) for r in rows]
        def download(rows,*a,**kw):
            available.extend(rows)
            return [("owned.mp4",{"vid":IGID})]
        with (patch.object(editor,"_search",side_effect=read),patch.object(editor,"prescreen",side_effect=screen),
              patch.object(editor,"acquisition_subject_context",return_value={}),
              patch.object(editor,"wikidata_is_human",return_value=False),
              patch.object(editor,"_download_moments",side_effect=download),
              patch.object(editor,"review_acquired_footage",return_value=[])):
            result={}
            got=editor.gather_footage("Ava Star",self.home,outcome=result,deadline=time.monotonic()+15)
        self.assertEqual(order,["tiktok","yt","instagram"])
        self.assertEqual(got,[("owned.mp4",{"vid":IGID})])
        self.assertEqual(available[0]["url"],IG)
        self.assertEqual(result["platform_status"]["tiktok"],"restricted")

    def test_telegram_diagnostic_goes_through_queue_without_rendering(self):
        with (patch.object(editor,'CFG_PATH',self.home/'cfg.json'),patch.object(editor,'INBOX',self.home),
              patch.dict(os.environ,EDITOR_ALLOWED_IDS="401")):
            bot=editor.Bot("45:fixture")
            bot.cfg["owner"]=bot.cfg["owner_chat"]=401
            bot.chat_cfg(401)["platforms"]="all"
            with (patch.object(bot,"send",return_value=dict(message_id=7)) as send,
                  patch.object(bot,"call",side_effect=AssertionError("no Telegram access")),
                  patch.object(editor,"_search",return_value=[]) as read):
                bot.handle({"chat":{"id":401,"type":"private"},"from":{"id":401},"text":"/sources Ava Star"})
                job=bot.jobs.get_nowait()
                self.assertTrue(job["source_check"])
                self.assertTrue(bot.journal.claim(job["_queue_id"]))
                bot.current=job
                bot.run_job(job)
                self.assertEqual(read.call_count,3)
                message=send.call_args.args[1]
                self.assertIn("TikTok 0 (empty)",message)
                self.assertIn("Instagram 0 (empty)",message)
