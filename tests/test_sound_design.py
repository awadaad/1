import unittest
import numpy as np
from studio import sound_design as sd


class Sound(unittest.TestCase):
    def test_effects_and_protected_silence(self):
        shots=[dict(t0=.6,sfx='whoosh'),dict(t0=1.5,sfx='hit')]
        for flags in ({'original':True},{'no_sfx':True}):
            self.assertFalse(sd.design_sfx_track(shots,2,**flags).any())
        fx=sd.design_sfx_track(shots,2,breaks=[(.5,.75)])
        self.assertEqual(fx.shape,(96000,2))
        self.assertGreater(abs(fx).max(),0)
        self.assertFalse(fx[24000:36000].any())

    def test_limiter_preserves_length(self):
        x=np.zeros((48000,2),np.float32)
        x[20000:21000]=np.random.default_rng(42).standard_normal((1000,2))*4
        y=sd.master_audio(x)
        self.assertEqual(x.shape,y.shape)
        self.assertLessEqual(abs(y).max(),.90)
        self.assertFalse(y[:20000].any())
