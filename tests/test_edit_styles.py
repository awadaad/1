import unittest
from studio import edit_styles as styles, campaign, director, picker


class Treatments(unittest.TestCase):
    def test_styles_are_independent(self):
        for key in styles.STYLES:
            a=styles.get_blueprint(key)
            a['arc'][0]=-1
            self.assertGreaterEqual(styles.get_blueprint(key)['arc'][0],0)
            ranked=styles.rank_treatments('other','Name','',{}, {},[],{},key)
            self.assertEqual([x['key'] for x in ranked],[key])

    def test_role_costs_and_timing(self):
        self.assertGreater(campaign.shot_priority(7,8,'reveal',0),campaign.shot_priority(7,8,'detail',0))
        for i in range(4):
            cuts,levels=campaign.timeline(15,dict(beats=list(range(15)),strength=[.8]*15),30,i,9)
            self.assertEqual((cuts[0],cuts[-1]),(0,15))
            self.assertEqual(len(levels),len(cuts))
            self.assertTrue(all(b>a for a,b in zip(cuts,cuts[1:])))
            self.assertGreater(cuts[-1]-cuts[-2],2.)

    def test_profile_changes_with_request(self):
        for request,tag in [('quiet luxury','luxury'),('emotional comeback','legacy'),
                            ('football','impact'),('groove','flow')]:
            self.assertIn(tag,picker.direction(request,.45,None,[])['intent_tags'])

    def test_protect_story(self):
        shots=[dict(t0=i,dur=1,story_target={'required':True}) for i in range(8)]
        bp=styles.get_blueprint('hard_phonk')
        director.AIDirectorOrchestrator().direct_fx_motivation(shots,[dict(at=0,strength=1,energy=1)],dict(blueprint=bp))
        self.assertTrue(all(p['transition_in']=='cut' for p in shots))
