import unittest
import numpy as np
from studio import fx_engine as fx


class Effects(unittest.TestCase):
    def test_source_time_is_monotone(self):
        for curve in fx.VELOCITY_CURVES:
            times,velocity=fx.build_velocity_map(61,30,1.43,curve=curve)
            self.assertEqual(times[0],0.)
            self.assertTrue(np.all(np.diff(times)>0))
            self.assertAlmostEqual(sum(velocity)/30,1.43)
            self.assertLess(times[-1],1.43)

    def test_transition_ends_and_flash_veto(self):
        a=np.full((64,96,3),20,np.uint8)
        b=np.full_like(a,210)
        for k in fx.TRANSITION_KINDS:
            np.testing.assert_array_equal(fx.blend_transition(a,b,1.,kind=k),b)
            mid=fx.blend_transition(a,b,.5,kind=k,use_flow=True)
            self.assertEqual(mid.shape,a.shape)
        np.testing.assert_array_equal(fx.blend_transition(a,b,.4,kind='flash',no_flash=True),b)

    def test_every_grade_and_safe_portrait_title(self):
        a=np.zeros((320,180,3),np.uint8)
        for look in fx.COLOR_GRADES:
            out=fx.apply_grade_and_halation(a,look=look)
            self.assertEqual((out.dtype,out.shape),(np.uint8,a.shape))
        text=fx.render_kinetic_title(a,'CIRCA SERIES ONE',t=.5,duration=1.)
        self.assertGreater(text.max(),0)
        self.assertEqual(text[:,:15].max(),0)
