"""Exercise job admission, early failures, and recording reuse without a bot or external I/O."""
import json
import os
from pathlib import Path
import queue
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

import editor_ai as e
from studio import campaign
from tests.audio_fixture import recording


class RecordingAndRouting(unittest.TestCase):
    def setUp(self):
        self.home=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.inbox=self.home/'input'
        self.inbox.mkdir()
        self.music=self.home/'music'
        self.music.mkdir()
        self.enterContext(patch.dict(os.environ,EDITOR_MUSIC_LIBRARY=str(self.music),EDITOR_ONLINE_MUSIC="0"))
        self.enterContext(patch.multiple(e,WORK=self.home/'work',CACHE=self.home/'cache',LAST=self.home/'last',
                                        LIBRARY_DIR=self.home/'library',INBOX=self.inbox,OUT_DIR=self.home/'out',
                                        AI_MODE='off',RUNNING_JOB=self.home/'running.json'))
        self.enterContext(patch.object(e,"save_cfg"))
        self.bot=b=e.Bot.__new__(e.Bot)
        b.cfg={'chats':{'1':{'ai':False,'inspire':False,'quality_mode':'masterpiece','candidates':4}}}
        b.current=None
        b.pending_opts={}
        b.jobs=queue.Queue()
        b.journal=e.JobJournal(self.home/"jobs.sqlite3")
        b.cancel_flag=threading.Event()
        b.is_allowed=lambda *a:True
        b.send=Mock(return_value={'message_id':7})
        b.call=Mock()
        b.edit=Mock(return_value=True)
        self.search=self.enterContext(patch.object(e,'gather_footage',side_effect=e.UserError("controlled search")))
        self.render=self.enterContext(patch.object(e,'make_edit',side_effect=e.UserError('controlled render')))

    def brief(self,text):
        self.bot.handle({'chat':{'id':1,'type':'private'},'from':{'id':1},'text':text})
        self.bot.run_job(self.bot.jobs.get_nowait())
        return self.bot.send.call_args.args[1]

    def test_bad_audio_and_bad_range_precede_search(self):
        (self.music/'Bad.wav').write_bytes(b"not audio")
        recording(self.music/'Short.wav',4)
        recording(self.music/'Quiet.wav',10,10)
        for text,reason in [("Missing","exact recording"),("Bad","decoded cleanly"),("Quiet","silent"),
                            ("Short from 0:09","remain"),("Short","lasts")]:
            with self.subTest(text=text):
                self.assertIn(reason,self.brief("Aster 8s song: "+text))
                self.search.assert_not_called()
                self.render.assert_not_called()

    def test_validated_recording_is_shared_read_only_and_checked_for_mutation(self):
        path=recording(self.music/'Cut.wav',12)
        with patch.object(e,"prepare_music",wraps=e.prepare_music) as prepare:
            checked=e.check_recording(dict(song='Cut',length=7,song_at=2.125,song_from='time'))
            a=e.recording_copy(checked)
            b=e.recording_copy(checked)
            self.assertEqual(round(a["start"]*48000),102000)
            self.assertTrue(np.shares_memory(a["audio"],b["audio"]))
            self.assertFalse(a["audio"].flags.writeable)
            a["start"]=0.
            self.assertEqual(b["start"],2.125)
            self.assertEqual(prepare.call_count,1)
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(e.UserError,"changed or disappeared"):
                e.recording_copy(checked)

    def test_local_folder_approved_copy_and_duration_and_one_job_override(self):
        d=self.inbox/'CIRCA'
        d.mkdir()
        for name in ('signature','detail','hero'):
            (d/(name+'.mp4')).touch()
        (d/'brand.json').write_text(json.dumps(dict(brand='CIRCA',length=15,product="One",category='product')),encoding='utf-8')
        for prompt,duration,quality in [('CIRCA',15,'masterpiece'),('CIRCA 12s quality:fast',12,'fast')]:
            self.assertIn("controlled render",self.brief(prompt))
            paths,o=self.render.call_args.args[:2]
            self.assertEqual(len(paths),3)
            self.assertEqual(o["_campaign"]["product"],"One")
            self.assertEqual(o['length'],duration)
            self.assertEqual(o["quality"],quality)
            if quality=="fast":
                self.assertNotIn("candidates",o)
        self.search.assert_not_called()

    def test_original_and_saved_upload_precedence(self):
        (self.home/'cache').mkdir(exist_ok=True)
        saved=recording(self.home/'cache'/'music_1_0123456789abcdef.wav',10)
        self.bot.cfg["chats"]["1"].update(music=str(saved))
        (self.inbox/'Aster.mp4').touch()
        self.assertIn("controlled render",self.brief("Aster original 8s"))
        self.assertIsNone(self.render.call_args.kwargs["recording"])
        self.assertIn("controlled render",self.brief("Aster 8s"))
        self.assertEqual(self.render.call_args.kwargs["recording"]["file"],saved)

    def test_brand_pack_validation_and_layout(self):
        for size in [(1280,720),(720,1280),(1080,1080)]:
            w,h=size
            pack=campaign.validate(dict(brand='CIRCA',product='Series 01',category='product',tagline='Time, in detail.',cta='Discover'))
            lockup=campaign.Lockup(pack,w,h,15)
            frame=np.full((h,w,3),32,np.uint8)
            self.assertTrue(np.array_equal(lockup.apply(frame,0.),frame))
            out=lockup.apply(frame,14.95)
            self.assertGreater(float(out.max()),180.)
            self.assertEqual(len(lockup.lines),4)
            end=0
            for _,(x,y,x2,y2),*rest in lockup.lines:
                self.assertGreater(x,0)
                self.assertGreater(y,end)
                self.assertLess(x2,w)
                self.assertLess(y2,h)
                end=y2
            if h>1.3*w:
                self.assertTrue(np.array_equal(out[:h//3-16],frame[:h//3-16]))
                self.assertLess(end,.8*h)

    def test_portrait_preserves_a_mark_wider_than_the_crop(self):
        pack=campaign.validate(dict(brand='One',framing={'Label.MP4':[.58,.96]}))
        self.assertIsNone(campaign.protected_span('scene.mp4',pack))
        frame=np.zeros((180,320,3),np.uint8)
        for file,l,r in [('signature.mp4',.30,.70),('label.mp4',.60,.94)]:
            span=campaign.protected_span(file,pack)
            self.assertLessEqual(span[0],l)
            self.assertGreaterEqual(span[1],r)
            frame[:]=0
            frame[70:100,round(320*l):round(320*l)+4,0]=255
            frame[70:100,round(320*r)-4:round(320*r),1]=255
            out=campaign.ProtectedView(180,320,span).compose(frame,0)
            self.assertEqual(out.shape,(320,180,3))
            self.assertGreater(out[160,:40,0].max(),220)
            self.assertGreater(out[160,-40:,1].max(),220)
        for invalid in [[.65,.4],[0,2],[True,1],[0.,float('nan')],"bad"]:
            with self.assertRaises(ValueError):
                campaign.validate(dict(brand='One',framing={'Label.mp4':invalid}))
