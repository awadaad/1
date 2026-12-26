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
