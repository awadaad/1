import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from studio import campaign, critic


class Pipeline(unittest.TestCase):
    def test_subject_to_campaign_title(self):
        import editor_ai as editor
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)/'CIRCA'
            folder.mkdir()
            (folder/'brand.json').write_text(json.dumps(dict(brand='CIRCA',style='luxury',length=15)))
            for name in ['hero.mp4','detail.mov']:(folder/name).touch()
            subject,brief=editor.person_from_text('CIRCA 12s song: Current from 0:04')
            sources,pack=campaign.collection(td,subject,editor.VIDEO_EXT)
            opts=campaign.configure(dict(editor.parse_opts(brief),length_set=True),pack)
            self.assertEqual(len(sources),2)
            self.assertEqual((opts['length'],opts['song_at'],opts['song']),(12,4.,'Current'))
            self.assertEqual(opts['style_archetype'],'luxury_reveal')
            layer=campaign.Lockup(pack,480,270,12.)
            src=np.zeros((270,480,3),np.uint8)
            self.assertFalse(layer.apply(src,0.).any())
            self.assertGreater(layer.apply(src,11.9).max(),200)
            self.assertEqual(campaign.collection(td,'../CIRCA',editor.VIDEO_EXT),([],None))

    def test_output_review_favors_visible_hook(self):
        frames=np.random.default_rng(5).integers(20,215,(120,54,96),dtype=np.uint8)
        args=(30,dict(joins=[]),dict(treatment='impact',cuts=[0.,2.]))
        normal=critic.editorial_review(frames,*args)
        frames[:28]=0
        dark=critic.editorial_review(frames,*args)
        self.assertGreater(normal['visible_opening'],dark['visible_opening'])
        self.assertGreater(dark['penalty'],normal['penalty'])

    def test_product_close_stays_on_the_quiet_side_at_real_output_size(self):
        pack=campaign.validate(dict(brand="CIRCA",product="SERIES 01",tagline="Time, in detail.",cta="Explore",accent="#030403"))
        rng=np.random.default_rng(42)
        image=np.zeros((540,960,3),np.uint8)
        # A visible edge pattern, rather than sensor noise that disappears after scaling.
        tiles=rng.integers(30,230,(54,55,3),dtype=np.uint8)
        image[:,:545]=np.repeat(np.repeat(tiles,10,axis=0),10,axis=1)[:,:545]
        for side,frame in [('right',image),('left',image[:,::-1].copy())]:
            overlay=campaign.Lockup(pack,960,540,10)
            for t in (7.65,7.70,7.74,7.80,8.35,9.98):
                rendered=overlay.apply(frame,t)
            self.assertEqual(side,overlay.position)
            product=slice(0,529) if side=='right' else slice(431,None)
            text=slice(660,None) if side=='right' else slice(0,300)
            np.testing.assert_array_equal(frame[:,product],rendered[:,product])
            self.assertGreater(rendered[:,text].max(),220)
            # Later movement cannot cause a distracting change of screen side.
            overlay.apply(frame[:,::-1],9.99)
            self.assertEqual(side,overlay.position)
        portrait=campaign.Lockup(pack,270,480,10)
        portrait.apply(image[:480,:270],9.9)
        self.assertEqual(portrait.position,'center')
        self.assertTrue(all(0<=l<r<=270 and 0<=t<b<=480 for _,(l,t,r,b),_,_ in portrait.lines))

    def test_campaign_uses_distinct_approved_roles_without_changing_clocks(self):
        import editor_ai as editor
        from copy import deepcopy
        sources=['hero.mp4','reveal.mp4','signature.mp4']
        pack=campaign.validate(dict(brand='CIRCA'))
        plan=[editor.shot(1,0.,duration,t0=t) for duration,t in ((1.5,0.),(1.,1.5),(2.8,2.5))]
        ans=[dict(dur=3.,scene=np.zeros(12),faces=[[]]*12,motion=np.ones(12),mx=np.full(12,.5)) for _ in sources]
        clocks=[(p['t0'],p['dur']) for p in plan]
        assign=editor.assign_campaign_shots
        self.assertEqual(assign(plan,ans,sources,pack,0,'',30),['hero','signature','reveal'])
        self.assertEqual([(p['t0'],p['dur']) for p in plan],clocks)
        self.assertEqual([p['src'] for p in plan],[0,2,1])
        self.assertTrue(all(p['s']+p['span']<=3. and p['speed']==1. for p in plan))
        for bad in (dict(story_target={'at':.2}),dict(dialogue=True),dict(ramp=True)):
            probe=deepcopy(plan)
            probe[0].update(bad)
            old=deepcopy(probe)
            self.assertIsNone(assign(probe,ans,sources,pack,0,'',30))
            self.assertEqual(probe,old)
        for reason in (dict(cut_times=[.6,1.3,1.9,2.6]),dict(needs_id=True,person_mode=True),
                       dict(bad_windows=[(0.,3.)])):
            revised=deepcopy(ans)
            revised[1].update(reason)
            self.assertIsNone(assign(plan,revised,sources,pack,0,'',30))
