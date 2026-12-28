"""Offline regression fixtures for local song timing and metadata-only research."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import editor_ai as e
from studio import music_research as research


def local_music(length=48):
    values = np.ones(length*100)
    return dict(dur=float(length), bpm=120., acc=dict(energy=values*.62, vocal=values*0, pause=values*0),
                downbeats_abs=np.arange(0., length, 2.), beats_abs=np.arange(0., length, .5),
                phrases_abs=[], rms=np.full(length*2,-17.), path='')


class RecordingTiming(unittest.TestCase):
    def setUp(self):
        self.identity = ('sample artist', 'demo tune')
        self.name = 'Sample Artist - Demo Tune'
        self.db = dict(artist='Sample Artist', title='Demo Tune',source='authorized local library')
        self.video = dict(title=self.name+' (Official Audio)',channel='Sample Artist - Topic',duration=48.,
                          id='Aa-Z29_yX20',heatmap=[dict(start_time=i, end_time=i+1,
                          value=.95 if i in (0,22,23,39) else .16) for i in range(48)])

    def test_artist_and_exact_version_are_required(self):
        self.assertEqual(research.recording_identity(self.name, {}), self.identity)
        self.assertEqual(research.recording_identity('Demo Tune', self.db), self.identity)
        self.assertIsNone(research.recording_identity('Demo Tune', {}))
        self.assertIsNone(research.recording_identity('Facet', dict(title='Facet',artist='EditorAI Originals')))
        good = self.video
        self.assertEqual(research.candidate_id([good], self.identity,48),good['id'])
        for bad in (dict(channel='Another Artist'),dict(title=self.name+' [Slowed]'),dict(id=12345678901),
                    dict(duration=float('nan')),dict(duration=52.),dict(track='Demo Tune Live'),
                    dict(id='not/an/id!!'),dict(artist='Another Artist')):
            self.assertIsNone(research.candidate_id([dict(good, **bad)],self.identity,48))
        self.assertIsNone(research.candidate_id([good,dict(good,id='wrongClip01')],self.identity,48))

    def test_replay_alignment_abstains_on_bad_or_uniform_maps(self):
        video = self.video
        def cues(v):
            return research.replay_cues(v,self.identity,48,video['id'])
        self.assertEqual(cues(video),[22.5,39.5])
        self.assertFalse(cues(dict(video,id='wrongClip02')))
        self.assertFalse(cues(dict(video,heatmap=video['heatmap'][:-5])))
        self.assertFalse(cues(dict(video,heatmap=[dict(x,value=1.) for x in video['heatmap']])))
        for bad in (dict(value=float('inf')),dict(end_time=2),dict(start_time=.1),dict(value=True)):
            bins = list(video['heatmap'])
            bins[9]=dict(bins[9],**bad)
            self.assertFalse(cues(dict(video,heatmap=bins)))

    def test_search_reads_only_timing_metadata_with_bounded_deadline(self):
        from yt_dlp import YoutubeDL
        def simulate(cmd,timeout):
            self.assertIn('--simulate',cmd)
            self.assertIn('--skip-download',cmd)
            self.assertIn('--no-playlist',cmd)
            self.assertTrue(0 < timeout <= 14)
            self.assertEqual(cmd[-1], 'https://www.youtube.com/watch?v='+self.video['id'])
            with YoutubeDL({'quiet':True}) as ydl:
                out = ydl.evaluate_outtmpl(cmd[cmd.index('--print')+1],dict(self.video,unrelated='ignore'))
            self.assertNotIn('ignore',out)
            return subprocess.CompletedProcess(cmd,0,stdout=out.encode())
        with (patch.dict(os.environ,EDITOR_SONG_RESEARCH="auto"), patch.dict(e.YT_BLOCK,bot=False),
              patch.object(e, '_search', return_value=[self.video]) as lookup,
              patch.object(e, '_ytdlp', return_value=['yt-dlp']),patch.object(e,'sh', side_effect=simulate)):
            opts = dict(song=self.name,inspire=True)
            self.assertEqual(e.replay_research(opts,self.db,48),([22.5,39.5],'matched'))
            self.assertIn('deadline',lookup.call_args.kwargs)
            with patch.object(e,'sh',side_effect=subprocess.TimeoutExpired([],1)):
                self.assertEqual(e.replay_research(opts,self.db,48),([], 'unavailable'))
            with patch.object(e,'sh',side_effect=e.Cancelled()):
                with self.assertRaises(e.Cancelled):
                    e.replay_research(opts,self.db,48)
            lookup.reset_mock()
            self.assertEqual(e.replay_research(dict(opts,inspire=False),self.db,48),([], 'local'))
            self.assertEqual(e.replay_research(opts,dict(self.db,source='yours'),48),([], 'local'))
            with patch.dict(os.environ, EDITOR_SONG_RESEARCH='local'):
                self.assertEqual(e.replay_research(opts,self.db,48),([], 'local'))
            lookup.assert_not_called()

    def test_owner_lines_markers_and_winning_window_are_aligned(self):
        mus=local_music()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'demo.wav'
            mus['path']=str(p)
            p.with_suffix('.wav.json').write_text('{"hooks":[-1,21,21,null,"bad",50, true]}')
            p.with_suffix('.lrc').write_text('[offset:+150]\n[00:20.15][00:36.15] testing one two\n[00:55.3]skip')
            sound={}
            mus['context']=e.section_context(mus,dict(ai=False,inspire=False),{},lambda *_:None,sound)
            self.assertEqual(mus['context']['lines'],[20.,36.])
            self.assertEqual(mus['context']['hints']['owner'],[21.])
            self.assertEqual(sound['research']['lyric_cues'],2)
            self.assertNotIn('testing',json.dumps(sound))
            with patch.object(e,'set_music_window') as choose:
                e.user_song_window(mus,8,dict(song_from='best'),sound)
            self.assertIn('owner hook marker',sound['section_reason'])
            self.assertTrue(14 <= choose.call_args.kwargs['start'] <= 21)
            self.assertGreater(sound['windows_compared'],10)
            p.with_suffix('.wav.json').write_text('???')
            self.assertFalse(research.owner_hints(p,48))

    def test_explicit_times_skip_scoring_and_survive_even_against_all_hints(self):
        mus=local_music()
        mus['context']=dict(hints={'owner':[22.]})
        sound={}
        with (patch.object(e,'song_sections',side_effect=AssertionError),
              patch.object(e,'set_music_window') as choose):
            e.user_song_window(mus,8,dict(song_from='time',song_at=4.125),sound)
            self.assertEqual(choose.call_args.kwargs['start'],4.125)
            self.assertEqual(sound['section_reason'],'requested timestamp')
            e.user_song_window(mus,8,dict(song_from='start'),sound)
            self.assertEqual(choose.call_args.kwargs['start'],0.)
            with self.assertRaises(e.UserError):
                e.user_song_window(mus,8,dict(song_from='time',song_at=45),sound)

    def test_periodic_grid_alone_does_not_establish_a_hook(self):
        mus=local_music()
        self.assertFalse(research.recurring_sections(mus))
        for key in ('energy','bass','kick'):
            mus['acc'][key]=np.tile(np.sin(np.arange(50)/10)**2,96)
        self.assertFalse(research.recurring_sections(mus))
        rng=np.random.default_rng(42)
        for key in ('energy','bass','kick'):
            values=np.repeat(rng.uniform(.1,.9,480),10)
            values[3000:3400]=values[600:1000]
            mus['acc'][key]=values
        repeated=research.recurring_sections(mus)
        self.assertIn(6.,repeated)
        self.assertIn(30.,repeated)

    def test_hint_can_win_without_lyrics_but_cannot_rescue_silence(self):
        mus=local_music()
        mus.update(context=dict(lines=[],refs=[],hooks=[],hints={'replay':[22.5]}))
        secs=e.song_sections(mus,8)
        self.assertIn('public replay peak',secs[0]['why'])
        self.assertEqual(secs[0]['start'],20.)
        mus['rms'][:64]=-99.
        with patch.object(e,'set_music_window') as choose:
            e.user_song_window(mus,8,{'song_from':'best'})
            self.assertGreaterEqual(choose.call_args.kwargs['start'],25.)


class BriefParsing(unittest.TestCase):
    def parse(self,text):
        name,rest=e.person_from_text(text)
        return name,e.parse_opts(rest)

    def test_literal_names_do_not_change_settings(self):
        for title in ('The Drop','Best Part','From 1:10','3D','01:02-01:14','No Lyrics','All Eyes','Slow'):
            with self.subTest(title=title):
                name,opts=self.parse(f'Messi song: "{title}" from 0:05 15s vertical')
                self.assertEqual(name,'Messi')
                self.assertEqual(opts,dict(song=title,song_from='time',song_at=5.,length=15,format='vertical'))
        for title in ('Artist - Vertical','Artist – Portrait','Artist — The Drop','Artist - 3D'):
            self.assertEqual(self.parse('Ada edit 12s song: '+title)[1],dict(length=12,song=title))
        for title in ('The Drop','Best Part','From the Start','90','The Eyes of Rain'):
            self.assertEqual(self.parse('Mike Tyson song: '+title)[1]['song'],title)

    def test_timestamp_and_range_choose_the_real_window(self):
        for prompt in ('CIRCA song: Orbit 0:10-0:20','CIRCA 10s using the song Orbit from 0:10 to 0:20',
                       'CIRCA 10s with song: Orbit @0:10','CIRCA 10s to the song Orbit at 0:10',
                       'CIRCA 10s • song: Orbit 0:10–0:20'):
            with self.subTest(prompt=prompt):
                name,opts=self.parse(prompt)
                self.assertEqual(name,'CIRCA')
                self.assertEqual(opts,dict(song='Orbit',song_from='time',song_at=10.,length=10))
        for bad in ('song: Orbit 0:35-0:20','song: Orbit 0:70-0:90','song: Orbit @0:80',
                    'song: Orbit 0:35-0:36','song: Orbit 0:30-1:00 @0:04','8s song: Orbit 0:05-0:17',
                    'song: Orbit 0:05-0:17.2','song: Orbit 0:30–0:49 0:30–0:49'):
            with self.subTest(bad=bad),self.assertRaises(e.UserError):
                e.song_at(bad)

    def test_product_and_campaign_directives(self):
        self.assertEqual(self.parse('Nike Air Max 97'),('Nike Air Max 97',{}))
        name,opts=self.parse('make a luxury watch ad for CIRCA 15 seconds')
        self.assertEqual(name,'CIRCA')
        self.assertEqual((opts['commercial'],opts['style_archetype'],opts['length']),(True,'luxury_reveal',15))
        name,opts=self.parse('BMW M4 • 15s • night drive • 9:16')
        self.assertEqual(name,'BMW M4')
        self.assertEqual(opts.get('format'),'vertical')

class MusicLibrary(unittest.TestCase):
    def test_tags_preserve_version_identity_and_sidecar_override(self):
        from studio import picker
        from mutagen.flac import FLAC
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            p=root/"07.flac"
            subprocess.run(['ffmpeg','-loglevel','error','-f','lavfi','-i','anullsrc=d=1',
                            '-metadata','title=Rain Sample','-metadata','artist=Example Artist',
                            '-metadata','genre=Industrial',str(p)],check=True)
            for request in ('07','Rain Sample','Rain Sample by Example Artist','Example Artist - Rain Sample'):
                recording,labels=picker.exact_named(root,request)
                self.assertEqual(p,recording)
                self.assertIn('industrial',picker.taste_tags(labels))
            audio=FLAC(p)
            audio['title']='Fresh Recording'
            audio.save()
            self.assertIsNone(picker.exact_named(root,'Rain Sample'))
            self.assertEqual(picker.exact_named(root,'Fresh Recording')[0],p)
            p.with_suffix('.flac.json').write_text('{"title":"Test Label","artist":"DJ"}')
            self.assertEqual(picker.exact_named(root,'DJ - Test Label')[0],p)
            q=root/'Remix.flac'
            p.rename(q)
            self.assertIsNone(picker.exact_named(root,'Fresh Recording'))
            self.assertEqual(picker.exact_named(root,'Remix')[0],q)

    def test_music_taste_is_small_category_local_and_requires_contrasting_ratings(self):
        from studio import picker
        good=dict(music_tags=['ambient','private-folder'],category='product',rating=5)
        bad=dict(music_tags=['impact','trap'],category='product',rating=1)
        self.assertEqual(picker.music_preferences([good]*8,'product'),{})
        self.assertEqual(picker.music_preferences([good]*4+[bad]*3,'product'),{})
        self.assertEqual(picker.music_preferences([good]*4+[bad]*4,'football'),{})
        fit=picker.music_preferences([good]*4+[bad]*4,'product')
        self.assertNotIn('private-folder',fit)
        self.assertGreater(fit['ambient'],0)
        self.assertLess(fit['impact'],0)
        self.assertLessEqual(abs(picker.preference_fit({'tags':['trap','impact']},fit)),.25)
        self.assertEqual(picker.taste_tags({'tags':['secret path','Drum and Bass','Drill']}),['drill','drum and bass'])

    def test_synth_tones_in_verified_pack_do_not_trigger_lyrics_or_vocal_penalties(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'Tracks'
            root.mkdir()
            for path,known in ((root/'Sample.flac',True),(root.parent/'Sample.flac',False)):
                path.touch()
                mus=local_music()
                mus['path']=str(path)
                mus['acc']['vocal']=np.ones(4800)
                mus['acc']['vocal_raw']=np.ones(4800)
                research.mark_instrumental(mus,root)
                self.assertEqual(bool(mus.get('instrumental')),known)
                for key in ('vocal','vocal_raw'):
                    self.assertEqual(bool(mus['acc'][key].any()),not known)
                with patch.object(e,'AI_MODE','auto'),patch.object(e,'transcribe',return_value=([],None,None)) as asr:
                    mus['context']=e.section_context(mus,dict(ai=True,inspire=False),{},lambda *_:None)
                    self.assertEqual(asr.call_count,int(not known))
                self.assertEqual(any("mid-vocal" in r['why'] for r in e.song_sections(mus,8)),not known)
